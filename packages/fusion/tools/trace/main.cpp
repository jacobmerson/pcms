// fio_trace: field-line tracing and Poincare plots, ported from Fusion-IO
// 1.x's trace tool (trace/main.cpp, trace/trace_integrator.cpp, Copyright (c)
// 2024 Nathaniel Ferraro, MIT License) to the batched pcms::fusion API.
//
// The command line, output files (out<n>, q.out, gplot, gplotpsi, gplot3D)
// and the fixed-step RK4 integration in phi are those of trace. What changes
// is the order of work: trace integrates one field line at a time with one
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
#include <cstdlib>
#include <deque>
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

struct TraceSource
{
  std::shared_ptr<pcms::fusion::Source> source;
  pcms::Function<Real> field;
  std::optional<pcms::Function<Real>> psi_norm;
  Real magaxis[2] = {0, 0};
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

/// A field line's state on the device: trace_integrator's integrator_data,
/// step_rk4's stages and the poloidal transit bookkeeping.
struct LineState
{
  Real R = 0, Z = 0;
  // the position at the start of the step
  Real last_R = 0, last_Z = 0;
  // the RK4 stages' increments
  Real kR[4] = {}, kZ[4] = {};
  bool active = true;
  // the step and RK4 stage in which the line left the domain
  int lost_step = 0;
  int lost_stage = 0;
  long evaluations = 0;
  int toroidal_transits = 0;
  int poloidal_transits = 0;
  Real q = 0;
  Real distance = 0;
  bool add = false;
  Real avg_steps_per_pol_transit = 0;
  Real steps_since_pol_transit = 0;
};

using LineStates = Kokkos::View<LineState*, pcms::DeviceMemorySpace>;
using LineIndices = Kokkos::View<const int*, pcms::DeviceMemorySpace>;
/// [plane crossing][line][R, Z, normalized flux]
using Punctures = Kokkos::View<Real***, pcms::DeviceMemorySpace>;

// The integration's kernels, over the lines `batch` (one point row each).
// Inactive lines are evaluated at the magnetic axis (`axis`), inside the
// domain, and their values are ignored.

/// Keeps the lines' positions as the step's start and writes the first RK4
/// stage's points at `phi`.
void StartStep(const LineStates& lines, const LineIndices& batch, Real phi,
               Kokkos::Array<Real, 2> axis, const DeviceReals& points)
{
  ForEach(
    "fio_trace::StartStep", batch.extent(0), KOKKOS_LAMBDA(size_t m) {
      auto& line = lines(batch(m));
      line.last_R = line.R;
      line.last_Z = line.Z;
      points(m, 0) = line.active ? line.R : axis[0];
      points(m, 1) = phi;
      points(m, 2) = line.active ? line.Z : axis[1];
    });
}

/// step_rk4's stage `stage` (0 to 3) of step `step` from the field `b` at
/// the stage's points: a line where `b` is NaN is lost, keeping its position
/// from before the step; the others take the stage's increment and, after
/// the last stage, the step. Writes the next stage's points at `next_phi`.
void Stage(const LineStates& lines, const LineIndices& batch, int step,
           int stage, Real dphi, const DeviceReals& b, Real next_phi,
           Kokkos::Array<Real, 2> axis, const DeviceReals& points)
{
  ForEach(
    "fio_trace::Stage", batch.extent(0), KOKKOS_LAMBDA(size_t m) {
      auto& line = lines(batch(m));
      Real dR = 0, dZ = 0;
      if (line.active) {
        line.evaluations++;
        if (Kokkos::isnan(b(m, 0)) || Kokkos::isnan(b(m, 1)) ||
            Kokkos::isnan(b(m, 2))) {
          line.active = false;
          line.lost_step = step;
          line.lost_stage = stage;
        } else {
          const Real RR = stage == 0   ? line.R
                          : stage == 3 ? line.R + line.kR[2]
                                       : line.R + line.kR[stage - 1] / 2.;
          line.kR[stage] = RR * dphi * b(m, 0) / b(m, 1);
          line.kZ[stage] = RR * dphi * b(m, 2) / b(m, 1);
          if (stage < 2) {
            dR = line.kR[stage] / 2.;
            dZ = line.kZ[stage] / 2.;
          } else if (stage == 2) {
            dR = line.kR[stage];
            dZ = line.kZ[stage];
          } else {
            line.R += line.kR[0] / 6. + line.kR[1] / 3. + line.kR[2] / 3. +
                      line.kR[3] / 6.;
            line.Z += line.kZ[0] / 6. + line.kZ[1] / 3. + line.kZ[2] / 3. +
                      line.kZ[3] / 6.;
          }
        }
      }
      if (stage < 3) {
        points(m, 0) = line.active ? line.R + dR : axis[0];
        points(m, 1) = next_phi;
        points(m, 2) = line.active ? line.Z + dZ : axis[1];
      }
    });
}

/// trace_integrator::integrate's bookkeeping after a step (`transit` when it
/// completes a toroidal transit); poloidal transits cross Z0.
void EndStep(const LineStates& lines, const LineIndices& batch, Real dphi,
             bool transit, Real Z0)
{
  ForEach(
    "fio_trace::EndStep", batch.extent(0), KOKKOS_LAMBDA(size_t m) {
      auto& line = lines(batch(m));
      if (!line.active) {
        return;
      }
      const Real R = line.R, Z = line.Z;
      const Real last_R = line.last_R, last_Z = line.last_Z;
      line.distance +=
        Kokkos::sqrt((R - last_R) * (R - last_R) + (Z - last_Z) * (Z - last_Z) +
                     R * last_R * dphi * dphi);
      if (transit) {
        line.toroidal_transits++;
      }
      const bool ptrans = (last_Z < Z0 && Z >= Z0) || (last_Z > Z0 && Z <= Z0);
      if (ptrans) {
        if (line.add) {
          line.poloidal_transits++;
          line.q =
            static_cast<Real>(line.toroidal_transits) / line.poloidal_transits;
          line.avg_steps_per_pol_transit =
            (line.avg_steps_per_pol_transit * (line.poloidal_transits - 1.) +
             line.steps_since_pol_transit) /
            line.poloidal_transits;
          line.steps_since_pol_transit = 0;
        }
        line.add = !line.add;
      } else {
        line.steps_since_pol_transit++;
      }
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

/// The points (R, `angle`, Z) where the lines crossed the plane at fraction
/// `f` of the step.
void PuncturePoints(const LineStates& lines, const LineIndices& batch, Real f,
                    Real angle, Kokkos::Array<Real, 2> axis,
                    const DeviceReals& points)
{
  ForEach(
    "fio_trace::PuncturePoints", batch.extent(0), KOKKOS_LAMBDA(size_t m) {
      const auto& line = lines(batch(m));
      points(m, 0) =
        line.active ? line.R * f + line.last_R * (1. - f) : axis[0];
      points(m, 1) = angle;
      points(m, 2) =
        line.active ? line.Z * f + line.last_Z * (1. - f) : axis[1];
    });
}

/// Records the active lines' crossings `points` and normalized flux `psi`
/// (or 0 where it is NaN or not evaluated) in `slot` of `punctures`.
void RecordPunctures(const LineStates& lines, const LineIndices& batch,
                     const DeviceReals& points, const DeviceReals& psi,
                     const Punctures& punctures, size_t slot)
{
  const bool with_psi = psi.extent(0) > 0;
  ForEach(
    "fio_trace::RecordPunctures", batch.extent(0), KOKKOS_LAMBDA(size_t m) {
      const int l = batch(m);
      if (!lines(l).active) {
        return;
      }
      punctures(slot, l, 0) = points(m, 0);
      punctures(slot, l, 1) = points(m, 2);
      punctures(slot, l, 2) =
        with_psi && !Kokkos::isnan(psi(m, 0)) ? psi(m, 0) : 0.;
    });
}

/// sum += values
void AddValues(const DeviceReals& sum, const DeviceReals& values)
{
  Kokkos::parallel_for(
    "fio_trace::AddValues",
    Kokkos::MDRangePolicy<pcms::DeviceMemorySpace::execution_space,
                          Kokkos::Rank<2>>(
      {0, 0}, {static_cast<int64_t>(values.extent(0)),
               static_cast<int64_t>(values.extent(1))}),
    KOKKOS_LAMBDA(const int64_t i, const int64_t c) {
      sum(i, c) += values(i, c);
    });
}

/// Field lines integrated together in phi (trace_integrator::integrate with
/// step_rk4, one line per seed point). The lines' state stays on the device:
/// each RK4 stage locates its points, evaluates the field there and runs a
/// kernel that consumes it in place and writes the next stage's points. A
/// line that leaves the domain is marked inactive on the device. Once per
/// toroidal transit the host reads the number of active lines, to drop the
/// inactive ones from the batch and to stop when none is left; the
/// punctures are copied back when their buffer is full and at the end, with
/// the lines' results.
class FieldLines
{
public:
  FieldLines(const std::vector<TraceSource>& sources, const Parameters& p,
             Real period)
    : sources_(sources), p_(p), period_(period)
  {
    // Sources on one geometry (the same file) share its located points.
    std::map<const pcms::Geometry*, size_t> located;
    for (const auto& source : sources_) {
      const auto geometry = source.field.GetSpace().GetGeometry();
      const auto [it, added] =
        located.emplace(geometry.get(), field_points_.size());
      if (added) {
        field_points_.emplace_back(geometry, Fill);
        systems_.push_back(geometry->GetCoordinateSystem());
      }
      points_of_.push_back(it->second);
    }
    if (sources_[0].psi_norm) {
      const auto geometry = sources_[0].psi_norm->GetSpace().GetGeometry();
      psi_norm_points_.emplace(geometry, Fill);
      psi_norm_system_ = geometry->GetCoordinateSystem();
    }
  }

  /// A field line: its seed point and the results of the integration.
  struct Line
  {
    Real R, Z;
    int toroidal_transits = 0;
    Real q = 0;
    std::vector<std::array<Real, 5>> punctures;
  };

  /// Integrates `lines` from phi0; lines that leave the domain are dropped.
  void Integrate(std::vector<Line>& lines, Real phi0)
  {
    const Real pd = p_.reverse ? -period_ : period_;
    const Real dphi = pd / p_.steps_per_transit;
    const int steps = p_.transits * p_.steps_per_transit + 1;
    const Real Z0 = sources_[0].magaxis[1];
    const size_t n = lines.size();
    // plane crossings recorded on the device between copies
    const size_t slots = std::clamp<size_t>(
      static_cast<size_t>(p_.transits + 1) * std::max(p_.nplanes, 1), 1,
      std::max<size_t>(1, (size_t{1} << 20) / std::max<size_t>(n, 1)));
    times.Time(times.upload, [&]() {
      std::vector<LineState> seeds(n);
      std::vector<int> all(n);
      for (size_t l = 0; l < n; ++l) {
        seeds[l].R = lines[l].R;
        seeds[l].Z = lines[l].Z;
        all[l] = static_cast<int>(l);
      }
      states_ = LineStates(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "fio_trace_lines"), n);
      Kokkos::deep_copy(states_,
                        Kokkos::View<const LineState*, Kokkos::HostSpace,
                                     Kokkos::MemoryUnmanaged>(seeds.data(), n));
      const Kokkos::View<int*, pcms::DeviceMemorySpace> batch(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "fio_trace_batch"), n);
      Kokkos::deep_copy(
        batch,
        Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
          all.data(), n));
      batch_ = batch;
      punctures_ = Punctures(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "fio_trace_punctures"),
        slots, n, 3);
      Kokkos::deep_copy(punctures_, NaN);
      Resize(n);
    });
    Real phi = phi0;
    int k = 0;
    for (int i = 0; i < steps && batch_.extent(0) > 0; ++i) {
      Real next_phi = phi + dphi;
      if (p_.reverse ? next_phi <= pd : next_phi >= pd) {
        next_phi -= pd;
        phi -= pd;
      }
      bool plot = false;
      Real pl = p_.angle;
      if (p_.nplanes <= 1) {
        plot = p_.reverse ? (phi > pl && next_phi <= pl)
                          : (phi < pl && next_phi >= pl);
      } else {
        for (int j = 0; j < p_.nplanes; ++j) {
          pl = pd * j / p_.nplanes + p_.angle;
          plot = p_.reverse ? (phi > pl && next_phi <= pl)
                            : (phi < pl && next_phi >= pl);
          if (plot) {
            break;
          }
        }
      }

      StepRK4(i, phi, dphi);
      const Real last_phi = phi;
      phi += dphi;

      k++;
      const bool transit = k == p_.steps_per_transit;
      if (transit) {
        k = 0;
      }
      times.Time(times.integrate,
                 [&]() { EndStep(states_, batch_, dphi, transit, Z0); });
      if (plot) {
        SavePunctures(pl, last_phi, dphi, lines);
      }
      if (transit) {
        times.Time(times.integrate, [&]() { DropInactive(); });
      }
    }
    CopyPunctures(lines);
    Kokkos::View<LineState*, Kokkos::HostSpace> states;
    times.Time(times.download, [&]() {
      states =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, states_);
    });
    ReportLost(states);
    for (size_t l = 0; l < n; ++l) {
      const auto& state = states(l);
      evaluations += state.evaluations;
      lines[l].toroidal_transits = state.toroidal_transits;
      lines[l].q = state.q;
      if (state.active) {
        const Real denom =
          state.poloidal_transits +
          state.steps_since_pol_transit / state.avg_steps_per_pol_transit;
        lines[l].q = state.toroidal_transits / denom;
      }
    }
  }

  /// the integration's phases, and the number of points evaluated
  PhaseTimes times;
  long evaluations = 0;

private:
  // Sizes the point and value rows for a batch of n lines.
  void Resize(size_t n)
  {
    const auto rows = [n](const std::string& label, size_t columns) {
      return DeviceReals(Kokkos::view_alloc(Kokkos::WithoutInitializing, label),
                         n, columns);
    };
    points_ = rows("fio_trace_points", 3);
    b_ = rows("fio_trace_field", 3);
    if (sources_.size() > 1) {
      values_ = rows("fio_trace_values", 3);
    }
    if (psi_norm_points_) {
      psi_ = rows("fio_trace_psi_norm", 1);
    }
  }

  // Drops the inactive lines from the batch.
  void DropInactive()
  {
    Kokkos::View<int*, pcms::DeviceMemorySpace> kept(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "fio_trace_batch"),
      batch_.extent(0));
    const auto active = static_cast<size_t>(KeepActive(states_, batch_, kept));
    if (active < batch_.extent(0)) {
      batch_ = Kokkos::subview(kept, Kokkos::make_pair(size_t{0}, active));
      Resize(active);
    }
  }

  // The magnetic axis, where inactive lines are evaluated.
  [[nodiscard]] Kokkos::Array<Real, 2> Axis() const
  {
    return {sources_[0].magaxis[0], sources_[0].magaxis[1]};
  }

  // The sum of the sources' fields at points_, in b_.
  void Field()
  {
    times.Time(times.locate, [&]() {
      for (size_t g = 0; g < field_points_.size(); ++g) {
        field_points_[g].Locate(Coordinates(systems_[g], points_));
      }
    });
    times.Time(times.evaluate, [&]() {
      for (size_t s = 0; s < sources_.size(); ++s) {
        const auto& field = sources_[s].field;
        auto& points = field_points_[points_of_[s]];
        if (s == 0) {
          points.Evaluate(field, Values(field, b_));
        } else {
          points.Evaluate(field, Values(field, values_));
          AddValues(b_, values_);
        }
      }
    });
  }

  // trace_integrator::step_rk4, step `step` of the batch's lines.
  void StepRK4(int step, Real phi, Real dphi)
  {
    const Real stage_phi[4] = {phi, phi + dphi / 2., phi + dphi / 2.,
                               phi + dphi};
    times.Time(times.integrate,
               [&]() { StartStep(states_, batch_, phi, Axis(), points_); });
    for (int stage = 0; stage < 4; ++stage) {
      Field();
      times.Time(times.integrate, [&]() {
        Stage(states_, batch_, step, stage, dphi, b_,
              stage < 3 ? stage_phi[stage + 1] : 0., Axis(), points_);
      });
    }
  }

  // Records the intercepts of the plotting plane pl crossed in the last step
  // by the active lines, with the normalized flux there (evaluated at the
  // first plane, as trace does).
  void SavePunctures(Real pl, Real last_phi, Real dphi,
                     std::vector<Line>& lines)
  {
    if (used_slots_ == punctures_.extent(0)) {
      CopyPunctures(lines);
    }
    const Real f = (pl - last_phi) / dphi;
    PuncturePoints(states_, batch_, f, p_.angle, Axis(), points_);
    if (psi_norm_points_) {
      const auto& psi_norm = *sources_[0].psi_norm;
      psi_norm_points_->Locate(Coordinates(psi_norm_system_, points_));
      psi_norm_points_->Evaluate(psi_norm, Values(psi_norm, psi_));
    }
    RecordPunctures(states_, batch_, points_, psi_, punctures_, used_slots_);
    slot_planes_.push_back(pl);
    ++used_slots_;
  }

  // Appends the recorded punctures to the lines, with theta about the axis,
  // and empties the record.
  void CopyPunctures(std::vector<Line>& lines)
  {
    if (used_slots_ == 0) {
      return;
    }
    decltype(Kokkos::create_mirror_view(punctures_)) punctures;
    times.Time(times.download, [&]() {
      punctures =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, punctures_);
    });
    const Real R0 = sources_[0].magaxis[0];
    const Real Z0 = sources_[0].magaxis[1];
    for (size_t slot = 0; slot < used_slots_; ++slot) {
      for (size_t l = 0; l < lines.size(); ++l) {
        const Real R = punctures(slot, l, 0), Z = punctures(slot, l, 1);
        if (std::isnan(R)) {
          continue;
        }
        const Real theta = std::atan2(Z - Z0, R - R0) * 180. / Pi;
        lines[l].punctures.push_back(
          {slot_planes_[slot] * 180. / Pi, R, Z, theta, punctures(slot, l, 2)});
      }
    }
    Kokkos::deep_copy(punctures_, NaN);
    slot_planes_.clear();
    used_slots_ = 0;
  }

  // Reports the lost lines in the order trace does: by step and stage, then
  // by line.
  static void ReportLost(
    const Kokkos::View<LineState*, Kokkos::HostSpace>& states)
  {
    std::vector<size_t> lost;
    for (size_t l = 0; l < states.extent(0); ++l) {
      if (!states(l).active) {
        lost.push_back(l);
      }
    }
    std::ranges::stable_sort(lost, [&](size_t a, size_t b) {
      return std::pair(states(a).lost_step, states(a).lost_stage) <
             std::pair(states(b).lost_step, states(b).lost_stage);
    });
    for (const size_t l : lost) {
      std::cerr << "lost at (" << states(l).R << ", " << states(l).Z << ")"
                << std::endl;
    }
  }

  const std::vector<TraceSource>& sources_;
  const Parameters& p_;
  Real period_;
  // the points located on each geometry of the sources' fields with its
  // coordinate system, the index of each source's geometry into them, and
  // the points of the first source's normalized flux
  std::deque<pcms::QueryPoints> field_points_;
  std::vector<std::shared_ptr<const pcms::CoordinateSystem>> systems_;
  std::vector<size_t> points_of_;
  std::optional<pcms::QueryPoints> psi_norm_points_;
  std::shared_ptr<const pcms::CoordinateSystem> psi_norm_system_;
  // the lines, and those integrated
  LineStates states_;
  LineIndices batch_;
  // per line of the batch: the stage's point, the field there, a source's
  // field, and the normalized flux at the punctures
  DeviceReals points_, b_, values_, psi_;
  // the punctures recorded since the last copy, and their planes
  Punctures punctures_;
  std::vector<Real> slot_planes_;
  size_t used_slots_ = 0;
};

// trace's create_source: -m3dc1 <file> <ts> <factor> <shift>, -geqdsk <file>,
// -gpec <dir>.
// Sources given the same file share one opened source, so their fields share
// its geometry and are evaluated at one set of located points.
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
  auto& source = opened[{format, path}];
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
  TraceSource result{source, source->CreateFunction(
                               pcms::fusion::Quantity::MagneticField, options)};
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
    << " <shift>, -geqdsk <gfile>, -gpec <dir>.\n"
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
  std::ofstream plot("gplot");
  plot << "set size ratio -1\nset xlabel 'R'\nset ylabel 'Z'\n"
       << "set pointsize 0.1\nset mapping cartesian\nplot ";
  for (int j = 0; j < p.surfaces; ++j) {
    plot << (j > 0 ? ",\\\n" : "") << "'out" << j << "' using 2:3 title ''";
  }
  plot << std::endl;
  std::ofstream psi("gplotpsi");
  psi << "set size ratio 1\nset xlabel 'theta'\nset ylabel 'psi'\n"
      << "set pointsize 0.1\nset mapping cartesian\nplot [-180:180] ";
  for (int j = 0; j < p.surfaces; ++j) {
    psi << (j > 0 ? ",\\\n" : "") << "'out" << j << "' using 4:5 title ''";
  }
  psi << std::endl;
  std::ofstream plot3d("gplot3D");
  plot3d << "set size ratio 1\nset xlabel 'X'\nset ylabel 'Y'\n"
         << "set zlabel 'Z'\nset pointsize 0.1\nset mapping cylindrical\n"
         << "set angles degrees\nsplot ";
  for (int j = 0; j < p.surfaces; ++j) {
    plot3d << (j > 0 ? ",\\\n" : "") << "'out" << j << "' u 1:3:2"
           << (p.nplanes > 12 ? " w lines" : "") << " title ''";
  }
  plot3d << std::endl;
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
                        .source->GetGeometry()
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
    lines.push_back({p.R0 + p.dR0 + p.dR * s, p.Z0 + p.dZ0 + p.dZ * s});
  }
  FieldLines tracer(sources, p, period);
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

  for (size_t j = 0; j < lines.size(); ++j) {
    if (p.pout) {
      std::ofstream out("out" + std::to_string(mine[j]));
      for (const auto& row : lines[j].punctures) {
        for (const Real v : row) {
          out << std::setiosflags(std::ios::scientific) << std::setw(20)
              << std::setprecision(12) << v;
        }
        out << '\n';
      }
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
