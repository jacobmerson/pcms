// fio_trace: field-line tracing and Poincare plots, ported from Fusion-IO
// 1.x's trace tool (trace/main.cpp, trace/trace_integrator.cpp, Copyright (c)
// 2024 Nathaniel Ferraro, MIT License) to the batched pcms::fusion API.
//
// The command line, q.out, the gnuplot scripts and the fixed-step RK4
// integration in phi are those of trace; the punctures of all surfaces go to
// one file, punctures.out, instead of one out<n> per surface. What changes is
// the order of work: trace integrates one field line at a time with one
// Fusion-IO call per point, while this integrates all of a rank's field lines
// together, with one batched evaluation per RK4 stage, and keeps them on the
// device. All lines start at the same phi and take the same steps, so they
// stay in lockstep; a line that leaves the domain is dropped.
//
// Not ported: the adaptive RK(5,4) integrator (-adaptive), surfaces of seed
// points (-ds, unimplemented in trace), and the DIII-D I-coil source
// (-diiid-i, disabled in trace).

#include <pcms/fusion/fusion.hpp>
#include <pcms/utility/coordinate_view.hpp>
#include <pcms/field/function_space.hpp>
#include <pcms/field/query_points.hpp>
#include <pcms/field/value_view.hpp>
#include <pcms/utility/arrays.hpp>
#include <pcms/utility/memory_spaces.hpp>
#include <Kokkos_Core.hpp>
#include <mpi.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace
{

using pcms::fusion::Real;
constexpr Real Pi = std::numbers::pi;

/// A source of the command line: its term of the magnetic field, its
/// normalized flux and its magnetic axis.
struct TraceSource
{
  pcms::fusion::SumTerm term;
  std::optional<pcms::Function<Real>> psi_norm;
  Real magaxis[2] = {0, 0};
};

/// What is traced: the sum of the sources' magnetic fields, and the first
/// source's normalized flux and magnetic axis.
struct TraceField
{
  pcms::Function<Real> b;
  std::optional<pcms::Function<Real>> psi_norm;
  Kokkos::Array<Real, 2> axis;
};

struct Parameters
{
  int transits = 100;
  int steps_per_transit = 100;
  int surfaces = 11;
  Real dR = 0, dZ = 0, dR0 = 0, dZ0 = 0;
  Real phi0 = 0;
  Real R0 = 0, Z0 = 0;
  bool R0_set = false, Z0_set = false;
  Real angle = 0;
  bool qout = true;
  bool pout = true;
  bool reverse = false;
  int nplanes = 1;
  bool timing = false;
  // evaluate M3D-C1 sources natively (pcms::fusion::Evaluation::Native)
  bool native = false;
};

/// Runs `functor(i)` for every i in [0, n) on the device.
template <typename Functor>
void ForEach(const char* label, size_t n, const Functor& functor)
{
  Kokkos::parallel_for(
    label, Kokkos::RangePolicy<pcms::DeviceMemorySpace::execution_space>(0, n),
    functor);
}

/// Seconds spent in the phases of the integration: copying the lines to the
/// device, locating the RK4 stages' points, evaluating the field there,
/// advancing the lines, and copying the results back. With `fence`, each
/// phase waits for its device work, so that it is not counted in the next
/// one.
struct PhaseTimes
{
  bool fence = false;
  double upload = 0, locate = 0, evaluate = 0, integrate = 0, download = 0;

  /// Runs `work`, adding its time to `phase`.
  template <typename Work>
  void Time(double& phase, const Work& work)
  {
    const auto start = std::chrono::steady_clock::now();
    work();
    if (fence) {
      Kokkos::fence("fio_trace::PhaseTimes");
    }
    phase +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
        .count();
  }
};

constexpr Real NaN = std::numeric_limits<Real>::quiet_NaN();

using DeviceReals = Kokkos::View<Real**, pcms::DeviceMemorySpace>;

/// Points outside the domain evaluate to NaN.
const pcms::OutOfBoundsPolicy Fill{pcms::OutOfBoundsMode::FILL, NaN};

/// The (R, phi, Z) rows of `points` as coordinates in `system`.
pcms::CoordinateView<pcms::DeviceMemorySpace> Coordinates(
  std::shared_ptr<const pcms::CoordinateSystem> system, DeviceReals points)
{
  return {std::move(system), pcms::MakeRank2View(points)};
}

/// `values` as the output rows of `function`'s values.
pcms::ValueView<Real, pcms::DeviceMemorySpace> Values(
  const pcms::Function<Real>& function, DeviceReals values)
{
  return {function.GetData().GetValueBasis(), pcms::MakeRank2View(values)};
}

/// A field line on the device: its position, the step's RK4 sum, and trace's
/// transit counts for q.
struct LineState
{
  Real R = 0, Z = 0;
  // sum of w_s k_s over the step's stages
  Real sum_R = 0, sum_Z = 0;
  bool active = true;
  int toroidal_transits = 0;
  int poloidal_transits = 0;
  // whether the next crossing of Z0 completes a poloidal transit
  bool add = false;
  Real q = 0;
  // trace's correction of q for a poloidal transit in progress
  Real avg_steps_per_pol_transit = 0;
  Real steps_since_pol_transit = 0;
};

using LineStates = Kokkos::View<LineState*, pcms::DeviceMemorySpace>;
using LineIndices = Kokkos::View<const int*, pcms::DeviceMemorySpace>;
using Flags = Kokkos::View<int*, pcms::DeviceMemorySpace>;

/// What the last RK4 stage of a step does besides advancing the lines.
struct StepEnd
{
  // completes a toroidal transit
  bool transit = false;
  // Z of the magnetic axis, whose crossings count poloidal transits
  Real Z0 = 0;
  // records the crossing of a plane at fraction f of the step, at `angle`
  bool plot = false;
  Real f = 0;
  Real angle = 0;
};

/// The lines' positions as the points at `phi`; inactive lines at `axis`,
/// inside the domain, where their values are ignored.
void WritePoints(const LineStates& lines, const LineIndices& batch, Real phi,
                 Kokkos::Array<Real, 2> axis, const DeviceReals& points)
{
  ForEach(
    "fio_trace::WritePoints", batch.extent(0), KOKKOS_LAMBDA(size_t m) {
      const auto& line = lines(batch(m));
      points(m, 0) = line.active ? line.R : axis[0];
      points(m, 1) = phi;
      points(m, 2) = line.active ? line.Z : axis[1];
    });
}

/// RK4 stage `stage` (0 to 3) of a step dphi from the field `b` at the stage's
/// `points`, overwritten by the points at `next_phi` of the next stage, or of
/// the next step after the last stage. A line where `b` is NaN is lost at its
/// position before the step. The last stage advances the lines and does
/// trace's bookkeeping (`end`).
void Stage(const LineStates& lines, const LineIndices& batch, int stage,
           Real dphi, const DeviceReals& b, const DeviceReals& points,
           Real next_phi, Kokkos::Array<Real, 2> axis, const StepEnd& end,
           const DeviceReals& crossing, const Flags& crossed)
{
  // the next stage's point is y + a k, and the step adds sum w k
  const Real a = stage == 2 ? 1. : 0.5;
  const Real w = stage == 0 || stage == 3 ? 1. / 6. : 1. / 3.;
  ForEach(
    "fio_trace::Stage", batch.extent(0), KOKKOS_LAMBDA(size_t m) {
      auto& line = lines(batch(m));
      if (line.active && (Kokkos::isnan(b(m, 0)) || Kokkos::isnan(b(m, 1)) ||
                          Kokkos::isnan(b(m, 2)))) {
        line.active = false;
      }
      Real R = axis[0], Z = axis[1];
      if (line.active) {
        const Real kR = points(m, 0) * dphi * b(m, 0) / b(m, 1);
        const Real kZ = points(m, 0) * dphi * b(m, 2) / b(m, 1);
        line.sum_R = (stage == 0 ? 0. : line.sum_R) + w * kR;
        line.sum_Z = (stage == 0 ? 0. : line.sum_Z) + w * kZ;
        if (stage < 3) {
          R = line.R + a * kR;
          Z = line.Z + a * kZ;
        } else {
          const Real last_R = line.R, last_Z = line.Z;
          line.R += line.sum_R;
          line.Z += line.sum_Z;
          R = line.R;
          Z = line.Z;
          if (end.transit) {
            line.toroidal_transits++;
          }
          if ((last_Z < end.Z0 && Z >= end.Z0) ||
              (last_Z > end.Z0 && Z <= end.Z0)) {
            if (line.add) {
              line.poloidal_transits++;
              line.q = static_cast<Real>(line.toroidal_transits) /
                       line.poloidal_transits;
              line.avg_steps_per_pol_transit =
                (line.avg_steps_per_pol_transit *
                   (line.poloidal_transits - 1.) +
                 line.steps_since_pol_transit) /
                line.poloidal_transits;
              line.steps_since_pol_transit = 0;
            }
            line.add = !line.add;
          } else {
            line.steps_since_pol_transit++;
          }
          if (end.plot) {
            crossing(m, 0) = R * end.f + last_R * (1. - end.f);
            crossing(m, 2) = Z * end.f + last_Z * (1. - end.f);
          }
        }
      }
      if (stage == 3 && end.plot) {
        crossing(m, 1) = end.angle;
        crossed(m) = line.active ? 1 : 0;
        if (!line.active) {
          crossing(m, 0) = axis[0];
          crossing(m, 2) = axis[1];
        }
      }
      points(m, 0) = R;
      points(m, 1) = next_phi;
      points(m, 2) = Z;
    });
}

/// The active lines of `batch`, in order, in the first rows of `kept`.
/// @return their number
long KeepActive(const LineStates& lines, const LineIndices& batch,
                const Kokkos::View<int*, pcms::DeviceMemorySpace>& kept)
{
  long total = 0;
  Kokkos::parallel_scan(
    "fio_trace::KeepActive",
    Kokkos::RangePolicy<pcms::DeviceMemorySpace::execution_space>(
      0, batch.extent(0)),
    KOKKOS_LAMBDA(size_t m, long& offset, bool final) {
      const int l = batch(m);
      if (lines(l).active) {
        if (final) {
          kept(offset) = l;
        }
        ++offset;
      }
    },
    total);
  return total;
}

/// Field lines integrated together in phi (trace_integrator::integrate with
/// step_rk4, one line per seed point), on the device. Each RK4 stage locates
/// its points, evaluates the field there and runs one kernel that consumes it
/// in place and writes the next stage's points. The host copies a plane's
/// crossings after the step that crosses it, and reads the number of active
/// lines once per toroidal transit, to drop the lost ones and to stop when
/// none is left.
class FieldLines
{
public:
  FieldLines(const TraceField& field, const Parameters& p, Real period)
    : field_(field),
      p_(p),
      period_(period),
      field_points_(field_.b.GetSpace().GetGeometry(), Fill),
      field_system_(field_.b.GetSpace().GetGeometry()->GetCoordinateSystem())
  {
    if (field_.psi_norm) {
      const auto geometry = field_.psi_norm->GetSpace().GetGeometry();
      psi_norm_points_.emplace(geometry, Fill);
      psi_norm_system_ = geometry->GetCoordinateSystem();
    }
  }

  /// A field line: its surface, seed point and q.
  struct Line
  {
    int surface;
    Real R, Z;
    int toroidal_transits = 0;
    Real q = 0;
  };

  /// The punctures, rows of six: surface, plane angle (degrees),
  /// R, Z, theta about the axis (degrees) and normalized flux.
  std::vector<Real> punctures;

  /// Integrates `lines` from phi0; lines that leave the domain are dropped.
  void Integrate(std::vector<Line>& lines, Real phi0)
  {
    const Real pd = p_.reverse ? -period_ : period_;
    const Real dphi = pd / p_.steps_per_transit;
    const int steps = p_.transits * p_.steps_per_transit + 1;
    const size_t n = lines.size();
    // trace keeps phi in one period: the phi a step starts from
    const auto crosses = [&](Real phi) {
      return p_.reverse ? phi <= pd : phi >= pd;
    };
    const auto step_phi = [&](Real phi) {
      return crosses(phi + dphi) ? phi - pd : phi;
    };
    times.Time(times.upload, [&]() {
      std::vector<LineState> seeds(n);
      std::vector<int> all(n);
      for (size_t l = 0; l < n; ++l) {
        seeds[l].R = lines[l].R;
        seeds[l].Z = lines[l].Z;
        all[l] = static_cast<int>(l);
      }
      states_ = LineStates("fio_trace_lines", n);
      Kokkos::deep_copy(states_,
                        Kokkos::View<const LineState*, Kokkos::HostSpace,
                                     Kokkos::MemoryUnmanaged>(seeds.data(), n));
      const Kokkos::View<int*, pcms::DeviceMemorySpace> batch("fio_trace_batch",
                                                              n);
      Kokkos::deep_copy(
        batch,
        Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
          all.data(), n));
      batch_ = batch;
      Resize(n);
      WritePoints(states_, batch_, step_phi(phi0), Axis(), points_);
    });
    Real phi = phi0;
    int k = 0;
    for (int i = 0; i < steps && batch_.extent(0) > 0; ++i) {
      Real next_phi = phi + dphi;
      if (crosses(next_phi)) {
        next_phi -= pd;
        phi -= pd;
      }
      Real pl = p_.angle;
      bool plot = false;
      for (int j = 0; j < std::max(p_.nplanes, 1) && !plot; ++j) {
        pl = p_.nplanes <= 1 ? p_.angle : pd * j / p_.nplanes + p_.angle;
        plot = p_.reverse ? (phi > pl && next_phi <= pl)
                          : (phi < pl && next_phi >= pl);
      }
      k = (k + 1) % p_.steps_per_transit;
      const StepEnd end{k == 0, field_.axis[1], plot, (pl - phi) / dphi,
                        p_.angle};
      const Real stage_phi[4] = {phi + dphi / 2., phi + dphi / 2., phi + dphi,
                                 step_phi(phi + dphi)};
      for (int stage = 0; stage < 4; ++stage) {
        Field();
        times.Time(times.integrate, [&]() {
          Stage(states_, batch_, stage, dphi, b_, points_, stage_phi[stage],
                Axis(), end, crossing_, crossed_);
        });
      }
      evaluations += 4 * static_cast<long>(batch_.extent(0));
      phi += dphi;
      if (plot) {
        Puncture(pl, lines);
      }
      if (end.transit) {
        DropInactive(step_phi(phi));
      }
    }
    Kokkos::View<LineState*, Kokkos::HostSpace> states;
    times.Time(times.download, [&]() {
      states =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, states_);
    });
    for (size_t l = 0; l < n; ++l) {
      const auto& state = states(l);
      lines[l].toroidal_transits = state.toroidal_transits;
      lines[l].q = state.q;
      if (state.active) {
        const Real denom =
          state.poloidal_transits +
          state.steps_since_pol_transit / state.avg_steps_per_pol_transit;
        lines[l].q = state.toroidal_transits / denom;
      } else {
        std::cerr << "lost at (" << state.R << ", " << state.Z << ")"
                  << std::endl;
      }
    }
  }

  /// the integration's phases, and the number of points evaluated
  PhaseTimes times;
  long evaluations = 0;

private:
  // Sizes the rows of a batch of n lines.
  void Resize(size_t n)
  {
    points_ = DeviceReals("fio_trace_points", n, 3);
    b_ = DeviceReals("fio_trace_field", n, 3);
    crossing_ = DeviceReals("fio_trace_crossing", n, 3);
    crossed_ = Flags("fio_trace_crossed", n);
    psi_ = DeviceReals("fio_trace_psi_norm", n, 1);
  }

  // Drops the lost lines from the batch, writing the others' points at phi.
  void DropInactive(Real phi)
  {
    const Kokkos::View<int*, pcms::DeviceMemorySpace> kept("fio_trace_batch",
                                                           batch_.extent(0));
    const auto active = static_cast<size_t>(KeepActive(states_, batch_, kept));
    if (active < batch_.extent(0)) {
      batch_ = Kokkos::subview(kept, Kokkos::make_pair(size_t{0}, active));
      Resize(active);
      WritePoints(states_, batch_, phi, Axis(), points_);
    }
  }

  // The magnetic axis, where lost lines are evaluated.
  [[nodiscard]] Kokkos::Array<Real, 2> Axis() const { return field_.axis; }

  // The field at points_, in b_.
  void Field()
  {
    times.Time(times.locate, [&]() {
      field_points_.Locate(Coordinates(field_system_, points_));
    });
    times.Time(times.evaluate, [&]() {
      field_points_.Evaluate(field_.b, Values(field_.b, b_));
    });
  }

  // Appends the lines' crossings of plane pl in the last step to the
  // punctures, with the normalized flux at trace's first plane.
  void Puncture(Real pl, std::vector<Line>& lines)
  {
    if (psi_norm_points_) {
      const auto& psi_norm = *field_.psi_norm;
      psi_norm_points_->Locate(Coordinates(psi_norm_system_, crossing_));
      psi_norm_points_->Evaluate(psi_norm, Values(psi_norm, psi_));
    }
    decltype(Kokkos::create_mirror_view(crossing_)) crossing, psi;
    decltype(Kokkos::create_mirror_view(crossed_)) crossed;
    Kokkos::View<const int*, Kokkos::HostSpace> batch;
    times.Time(times.download, [&]() {
      crossing =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, crossing_);
      crossed =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, crossed_);
      psi = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, psi_);
      batch = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, batch_);
    });
    const Real R0 = field_.axis[0];
    const Real Z0 = field_.axis[1];
    for (size_t m = 0; m < batch.extent(0); ++m) {
      if (crossed(m) == 0) {
        continue;
      }
      const Real R = crossing(m, 0), Z = crossing(m, 2);
      const Real theta = std::atan2(Z - Z0, R - R0) * 180. / Pi;
      punctures.insert(
        punctures.end(),
        {static_cast<Real>(lines[batch(m)].surface), pl * 180. / Pi, R, Z,
         theta, psi_norm_points_ && !std::isnan(psi(m, 0)) ? psi(m, 0) : 0.});
    }
  }

  const TraceField& field_;
  const Parameters& p_;
  Real period_;
  // the points located on the field's and the normalized flux's geometries,
  // with their coordinate systems
  pcms::QueryPoints field_points_;
  std::shared_ptr<const pcms::CoordinateSystem> field_system_;
  std::optional<pcms::QueryPoints> psi_norm_points_;
  std::shared_ptr<const pcms::CoordinateSystem> psi_norm_system_;
  // the lines, and those integrated
  LineStates states_;
  LineIndices batch_;
  // per line of the batch: the stage's point and the field there
  DeviceReals points_, b_;
  // per line of the batch: its crossing of a plane in the last step, whether
  // it crossed (was active), and the normalized flux there
  DeviceReals crossing_, psi_;
  Flags crossed_;
};

// trace's create_source: -m3dc1 <file> <ts> <factor> <shift>, -geqdsk <file>,
// -gpec <dir>.
// Sources given the same file (by its canonical path) share one opened
// source, whose terms pcms::fusion::CreateSum sums.
using OpenSources = std::map<std::pair<pcms::fusion::Format, std::string>,
                             std::shared_ptr<pcms::fusion::Source>>;

TraceSource CreateSource(pcms::fusion::Format format,
                         const std::vector<std::string>& a, OpenSources& opened,
                         bool native)
{
  if (a.empty() && format != pcms::fusion::Format::M3DC1) {
    throw std::runtime_error("a file name must be provided");
  }
  const std::string path = a.empty() ? "C1.h5" : a[0];
  auto& source =
    opened[{format, std::filesystem::weakly_canonical(path).string()}];
  if (source == nullptr) {
    source = pcms::fusion::Open(format, path,
                                native && format == pcms::fusion::Format::M3DC1
                                  ? pcms::fusion::Evaluation::Native
                                  : pcms::fusion::Evaluation::FusionIO);
  }
  pcms::fusion::Options options;
  Real slice_time = 0;
  if (format == pcms::fusion::Format::M3DC1) {
    options.part = pcms::fusion::Part::Perturbed;
    options.timeslice = -1;
  }
  if (a.size() >= 2) {
    const int timeslice = std::atoi(a[1].c_str());
    std::cerr << "Time slice " << timeslice << std::endl;
    options.timeslice = timeslice;
    const auto times = source->Times();
    if (timeslice >= 0 && timeslice < static_cast<int>(times.size())) {
      slice_time = times[timeslice];
      std::cerr << "Slice time = " << slice_time << std::endl;
    }
  }
  if (a.size() >= 3) {
    options.linear_scale = std::atof(a[2].c_str());
  }
  if (a.size() >= 4) {
    options.phase = std::atof(a[3].c_str()) * Pi / 180.;
  }
  TraceSource result{{source, options}};
  auto equilibrium = options;
  equilibrium.part = pcms::fusion::Part::Equilibrium;
  try {
    result.psi_norm = source->CreateFunction(
      pcms::fusion::Quantity::PoloidalFluxNorm, equilibrium);
  } catch (const std::exception&) {
    std::cerr << "Warning: couldn't open psi_norm field" << std::endl;
  }
  const auto R =
    source->EvaluateSeries(pcms::fusion::Series::MagneticAxisR, slice_time);
  const auto Z =
    source->EvaluateSeries(pcms::fusion::Series::MagneticAxisZ, slice_time);
  if (!R || !Z) {
    throw std::runtime_error("couldn't load the magnetic axis");
  }
  result.magaxis[0] = *R;
  result.magaxis[1] = *Z;
  return result;
}

void PrintHelp()
{
  std::cout
    << "Usage:\n"
    << "\tfio_trace <sources> -dR <dR> -dZ <dZ> -dR0 <dR0> -dZ0 <dZ0> /\n"
    << "\t   -p <pts> -t <trans> -s <steps> -a <angle> -phi0 <phi0> \n"
    << "\t   -pout <pplot> -qout <qplot> -n <nplanes> -timing -native\n\n"
    << " As Fusion-IO 1.x's trace (see trace -h), with -timing to print the\n"
    << " time spent locating the points, evaluating the field, updating\n"
    << " the lines and copying them (each fenced), and -native to evaluate\n"
    << " M3D-C1 sources natively. Sources: -m3dc1 <c1_file> <ts> <factor>\n"
    << " <shift>, -geqdsk <gfile>, -gpec <dir>. Several sources are summed\n"
    << " before tracing; they must be of one file.\n"
    << std::endl;
}

bool ParseCommandLine(int argc, char* argv[], Parameters& p,
                      std::vector<TraceSource>& sources)
{
  const std::vector<std::string> options = {
    "-gpec", "-geqdsk", "-m3dc1", "-dR",      "-dZ",   "-dR0",    "-dZ0",
    "-R0",   "-Z0",     "-p",     "-t",       "-s",    "-a",      "-pout",
    "-qout", "-phi0",   "-n",     "-reverse", "-tavg", "-timing", "-native"};
  std::vector<std::pair<std::string, std::vector<std::string>>> parsed;
  OpenSources opened;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (std::find(options.begin(), options.end(), arg) != options.end()) {
      parsed.push_back({arg, {}});
    } else if (arg == "-adaptive" || arg == "-ds" || arg == "-diiid-i") {
      std::cerr << arg << " is not supported by fio_trace" << std::endl;
      return false;
    } else if (parsed.empty()) {
      std::cerr << "Unrecognized option " << arg << std::endl;
      return false;
    } else {
      parsed.back().second.push_back(arg);
    }
  }
  // sources are created as they are parsed, so this goes first
  p.native = std::ranges::any_of(
    parsed, [](const auto& option) { return option.first == "-native"; });
  for (const auto& [opt, a] : parsed) {
    const auto one = [&]() {
      if (a.size() != 1) {
        throw std::runtime_error("Incorrect number of arguments for option " +
                                 opt);
      }
      return a[0];
    };
    if (opt == "-m3dc1") {
      sources.push_back(
        CreateSource(pcms::fusion::Format::M3DC1, a, opened, p.native));
    } else if (opt == "-geqdsk") {
      sources.push_back(
        CreateSource(pcms::fusion::Format::GEQDSK, a, opened, p.native));
    } else if (opt == "-gpec") {
      sources.push_back(
        CreateSource(pcms::fusion::Format::GPEC, a, opened, p.native));
    } else if (opt == "-dR") {
      p.dR = std::atof(one().c_str());
    } else if (opt == "-dZ") {
      p.dZ = std::atof(one().c_str());
    } else if (opt == "-dR0") {
      p.dR0 = std::atof(one().c_str());
    } else if (opt == "-dZ0") {
      p.dZ0 = std::atof(one().c_str());
    } else if (opt == "-R0") {
      p.R0 = std::atof(one().c_str());
      p.R0_set = true;
    } else if (opt == "-Z0") {
      p.Z0 = std::atof(one().c_str());
      p.Z0_set = true;
    } else if (opt == "-p") {
      p.surfaces = std::atoi(one().c_str());
    } else if (opt == "-t") {
      p.transits = std::atoi(one().c_str());
    } else if (opt == "-s") {
      p.steps_per_transit = std::atoi(one().c_str());
    } else if (opt == "-a") {
      p.angle = std::atof(one().c_str()) * Pi / 180.;
    } else if (opt == "-phi0") {
      p.phi0 = std::atof(one().c_str()) * Pi / 180.;
    } else if (opt == "-n") {
      p.nplanes = std::atoi(one().c_str());
    } else if (opt == "-pout") {
      p.pout = std::atoi(one().c_str()) == 1;
    } else if (opt == "-qout") {
      p.qout = std::atoi(one().c_str()) == 1;
    } else if (opt == "-reverse") {
      p.reverse = true;
    } else if (opt == "-tavg") {
      one(); // accepted for compatibility; trace does not use it either
    } else if (opt == "-timing") {
      p.timing = true;
    }
  }
  return true;
}

void WriteGnuplotScripts(const Parameters& p)
{
  std::ofstream("gplot")
    << "set size ratio -1\nset xlabel 'R'\nset ylabel 'Z'\n"
    << "set pointsize 0.1\nset mapping cartesian\n"
    << "plot 'punctures.out' using 3:4:1 lc variable title ''" << std::endl;
  std::ofstream("gplotpsi")
    << "set size ratio 1\nset xlabel 'theta'\nset ylabel 'psi'\n"
    << "set pointsize 0.1\nset mapping cartesian\n"
    << "plot [-180:180] 'punctures.out' using 5:6:1 lc variable title ''"
    << std::endl;
  std::ofstream("gplot3D")
    << "set size ratio 1\nset xlabel 'X'\nset ylabel 'Y'\n"
    << "set zlabel 'Z'\nset pointsize 0.1\nset mapping cylindrical\n"
    << "set angles degrees\nsplot 'punctures.out' u 2:4:3:1"
    << (p.nplanes > 12 ? " w lines" : "") << " lc variable title ''"
    << std::endl;
}

/// Writes the punctures of all ranks, gathered on rank 0, to punctures.out:
/// one row per puncture, grouped by surface (a blank line between surfaces)
/// and in integration order within one.
void WritePunctures(const std::vector<Real>& local, int rank, int size)
{
  constexpr int Columns = 6;
  const int count = static_cast<int>(local.size());
  std::vector<int> counts(size), offsets(size);
  MPI_Gather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
  for (int r = 1; r < size; ++r) {
    offsets[r] = offsets[r - 1] + counts[r - 1];
  }
  std::vector<Real> all(rank == 0 ? offsets[size - 1] + counts[size - 1] : 0);
  MPI_Gatherv(local.data(), count, MPI_DOUBLE, all.data(), counts.data(),
              offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
  if (rank != 0) {
    return;
  }
  std::vector<size_t> rows(all.size() / Columns);
  std::iota(rows.begin(), rows.end(), size_t{0});
  std::ranges::stable_sort(rows, [&](size_t a, size_t b) {
    return all[Columns * a] < all[Columns * b];
  });
  std::string text;
  text.reserve(rows.size() * (Columns * 20 + 1) + 1);
  char buffer[32];
  for (size_t i = 0; i < rows.size(); ++i) {
    const Real* row = &all[Columns * rows[i]];
    if (i > 0 && row[0] != all[Columns * rows[i - 1]]) {
      text += '\n';
    }
    std::snprintf(buffer, sizeof(buffer), "%d", static_cast<int>(row[0]));
    text += buffer;
    for (int c = 1; c < Columns; ++c) {
      std::snprintf(buffer, sizeof(buffer), " %.12e", row[c]);
      text += buffer;
    }
    text += '\n';
  }
  std::ofstream("punctures.out") << text;
}

int Run(int argc, char* argv[], int rank, int size)
{
  Parameters p;
  std::vector<TraceSource> sources;
  if (!ParseCommandLine(argc, argv, p, sources)) {
    PrintHelp();
    return 1;
  }
  if (sources.empty()) {
    std::cerr << "No sources specified.  Returning." << std::endl;
    PrintHelp();
    return 1;
  }
  // pcms::fusion sources are cylindrical, which trace calls toroidal.
  std::cerr << "Geometry: toroidal" << std::endl;
  const Real period = sources[0]
                        .term.source->GetGeometry()
                        ->GetCoordinateSystem()
                        ->PeriodicAxes()
                        .front()
                        .length;
  std::cerr << "Period: " << period << std::endl;
  const Real R_axis = sources[0].magaxis[0];
  const Real Z_axis = sources[0].magaxis[1];
  std::cerr << "Magnetic axis is at ( " << R_axis << ", " << Z_axis << ")"
            << std::endl;
  if (!p.R0_set) {
    p.R0 = R_axis;
  }
  if (!p.Z0_set) {
    p.Z0 = Z_axis;
  }
  if (p.dR0 == 0.) {
    p.dR0 = p.dR;
  }
  if (rank == 0 && p.pout) {
    WriteGnuplotScripts(p);
  }

  // Surfaces are dealt round-robin to ranks, as in trace.
  std::vector<int> mine;
  for (int s = rank; s < p.surfaces; s += size) {
    mine.push_back(s);
  }
  std::vector<FieldLines::Line> lines;
  for (const int s : mine) {
    lines.push_back({s, p.R0 + p.dR0 + p.dR * s, p.Z0 + p.dZ0 + p.dZ * s});
  }
  // the sources' fields are static, so they are summed once, before tracing
  std::vector<pcms::fusion::SumTerm> terms;
  for (const auto& source : sources) {
    terms.push_back(source.term);
  }
  const TraceField field{
    pcms::fusion::CreateSum(pcms::fusion::Quantity::MagneticField, terms),
    std::move(sources[0].psi_norm), Kokkos::Array<Real, 2>{R_axis, Z_axis}};
  FieldLines tracer(field, p, period);
  tracer.times.fence = p.timing;
  const auto start = std::chrono::steady_clock::now();
  tracer.Integrate(lines, p.phi0);
  const double seconds =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
  std::cerr << "Computation completed in " << seconds << " s." << std::endl;
  if (p.timing) {
    const auto& t = tracer.times;
    const double field = t.locate + t.evaluate;
    std::cerr << "rank " << rank << ": " << lines.size() << " field lines, "
              << tracer.evaluations << " point evaluations, " << field
              << " s evaluating the field ("
              << 1e9 * field / std::max(1L, tracer.evaluations)
              << " ns per point), " << seconds << " s integrating\n"
              << "rank " << rank << ": " << t.upload << " s upload, "
              << t.locate << " s locate, " << t.evaluate << " s evaluate, "
              << t.integrate << " s RK4 updates, " << t.download
              << " s download" << std::endl;
  }

  if (p.pout) {
    const auto write_start = std::chrono::steady_clock::now();
    WritePunctures(tracer.punctures, rank, size);
    if (p.timing && rank == 0) {
      std::cerr << "rank 0: "
                << std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - write_start)
                     .count()
                << " s writing punctures.out" << std::endl;
    }
  }

  // Gather r and q of every surface on rank 0, in surface order.
  // q.out holds the mean, min and max of q over a surface's seed points,
  // trace's mean weighted by toroidal transits; with one seed point per
  // surface they agree, except that the mean is NaN without a full transit.
  std::vector<Real> local(3 * lines.size());
  for (size_t j = 0; j < lines.size(); ++j) {
    const int s = mine[j];
    const Real R = p.R0 + p.dR0 + p.dR * s;
    const Real Z = p.Z0 + p.dZ0 + p.dZ * s;
    const Real transits = lines[j].toroidal_transits;
    local[3 * j] =
      std::sqrt((R - R_axis) * (R - R_axis) + (Z - Z_axis) * (Z - Z_axis));
    // trace's transit-weighted mean, kept as q * transits / transits so it
    // matches trace bit for bit (and is NaN without a full transit).
    local[3 * j + 1] = lines[j].q * transits / transits;
    local[3 * j + 2] = lines[j].q;
  }
  std::vector<int> counts(size), offsets(size);
  const int count = static_cast<int>(local.size());
  MPI_Gather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
  for (int r = 1; r < size; ++r) {
    offsets[r] = offsets[r - 1] + counts[r - 1];
  }
  std::vector<Real> all(3 * p.surfaces);
  MPI_Gatherv(local.data(), count, MPI_DOUBLE, all.data(), counts.data(),
              offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
  if (rank == 0 && p.qout) {
    std::ofstream q("q.out");
    for (int s = 0; s < p.surfaces; ++s) {
      // Surface s is the (s / size)-th surface of rank s % size.
      const int i = offsets[s % size] + 3 * (s / size);
      q << all[i] << '\t' << all[i + 1] << '\t' << all[i + 2] << '\t'
        << all[i + 2] << '\n';
    }
  }
  if (rank == 0) {
    std::cerr << "===============================\n"
              << "Poincare computation complete.\n"
              << "To view Poincare plot, use 'gnuplot gplot'" << std::endl;
  }
  return 0;
}

} // namespace

int main(int argc, char* argv[])
{
  MPI_Init(&argc, &argv);
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  int result = 0;
  {
    Kokkos::ScopeGuard kokkos(argc, argv);
    try {
      result = Run(argc, argv, rank, size);
    } catch (const std::exception& e) {
      std::cerr << "fio_trace: " << e.what() << std::endl;
      result = 1;
    }
  }
  MPI_Finalize();
  return result;
}
