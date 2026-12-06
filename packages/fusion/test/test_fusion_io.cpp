#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <Kokkos_Core.hpp>
#include <pcms/configuration.hpp>
#include <pcms/field/coordinate_map.hpp>
#include <pcms/field/detail/simple_field_data.hpp>
#include <pcms/utility/coordinate_systems/cartesian.hpp>
#include <pcms/utility/coordinate_systems/cylindrical.hpp>
#include <pcms/backends/uniform_grid/geometry.hpp>
#include <pcms/field/function_spaces.hpp>
#include <pcms/field/gradient_source.hpp>
#include <pcms/fusion/fusion.hpp>
#include "fusion_io_space.hpp"
#include "fusion_io_source.hpp"
#include <pcms/transfer/interpolator.hpp>
#include <pcms/eqdsk/eqdsk.hpp>
#include "test_utils.hpp"
#include <hdf5.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using pcms::DeviceMemorySpace;
using pcms::HostMemorySpace;
using pcms::Real;
using pcms::ValueBasis;
using pcms::fusion::test::EvaluateAt;
using pcms::fusion::test::EvaluateGradientAt;

namespace
{

// The Fusion-IO example data (fusion-io/examples/data) in the test data.
const std::string GeqdskFile =
  std::string(PCMS_FUSION_TEST_DATA_DIR) + "/geqdsk/g158115.04701";
const std::string M3DC1File =
  std::string(PCMS_FUSION_TEST_DATA_DIR) + "/m3dc1/C1.h5";

// Fusion-IO's poloidal flux field is the total flux 2 pi R A_phi; geqdsk
// files and Fusion-IO's flux series are per radian.
constexpr Real TwoPi = 2.0 * std::numbers::pi;

Real EvaluateSeries(fio_source& source, int type)
{
  fio_series* opened = nullptr;
  const int status = source.get_series(type, &opened);
  const std::unique_ptr<fio_series> series(opened);
  REQUIRE(status == FIO_SUCCESS);
  Real value = 0.0;
  REQUIRE(series->eval(0.0, &value) == FIO_SUCCESS);
  return value;
}

} // namespace

TEST_CASE("Fusion-IO geqdsk poloidal flux matches the grid values")
{
  const auto psi = pcms::fusion::Open(pcms::fusion::Format::GEQDSK, GeqdskFile)
                     ->CreateFunction(pcms::fusion::Quantity::PoloidalFlux);

  // Fusion-IO's interpolant reproduces the grid values (read here by PCMS's
  // own reader) at the grid nodes, and phi must not matter.
  const pcms::EQDSKData eqdsk(GeqdskFile);
  const auto flux =
    Kokkos::create_mirror_view_and_copy(HostMemorySpace(), eqdsk.PSIZR);
  std::vector<Real> points;
  std::vector<Real> expected;
  for (int i : {eqdsk.GetNW() / 3, eqdsk.GetNW() / 2}) {
    for (int j : {eqdsk.GetNH() / 3, eqdsk.GetNH() / 2}) {
      for (Real phi : {0.0, 1.3}) {
        points.insert(points.end(), {eqdsk.GetR(i), phi, eqdsk.GetZ(j)});
        expected.push_back(TwoPi * flux(eqdsk.GetPsiIndex(i, j)));
      }
    }
  }
  const auto result = EvaluateAt(psi, points);
  for (size_t i = 0; i < expected.size(); ++i) {
    CAPTURE(i, points[3 * i], points[3 * i + 2]);
    REQUIRE_THAT(result(i, 0),
                 WithinRel(expected[i], pcms::fusion::test::EvalTol));
  }
}

TEST_CASE("Fusion-IO M3D-C1 fields")
{
  auto source = pcms::fusion::detail::OpenFusionIOSource(
    pcms::fusion::Format::M3DC1, M3DC1File);
  const auto opened = pcms::fusion::Open(pcms::fusion::Format::M3DC1, M3DC1File,
                                         pcms::fusion::Evaluation::FusionIO);
  auto psi = opened->CreateFunction(pcms::fusion::Quantity::PoloidalFlux);
  auto a = opened->CreateFunction(pcms::fusion::Quantity::VectorPotential);
  const ValueBasis basis = a.GetData().GetValueBasis();
  REQUIRE(*basis.system == *pcms::csys::CreateCylindricalRThetaZ());
  REQUIRE(basis.scaling == pcms::ComponentScaling::Physical);
  REQUIRE(basis.variance == pcms::values::Vector);

  // The binding stores each point's search hint as sizeof_search_hint()
  // zero-initialized bytes (an element guess for M3D-C1). Revisit it if this
  // changes.
  REQUIRE(source->Get().sizeof_search_hint() == sizeof(int));

  SECTION("the flux at the magnetic axis is the axis flux")
  {
    const Real r = EvaluateSeries(source->Get(), FIO_MAGAXIS_R);
    const Real z = EvaluateSeries(source->Get(), FIO_MAGAXIS_Z);
    const auto result = EvaluateAt(psi, {r, 0.0, z});
    REQUIRE_THAT(
      result(0, 0),
      WithinRel(TwoPi * EvaluateSeries(source->Get(), FIO_MAGAXIS_PSI), 1e-3));
  }

  SECTION("vector components are in (R, phi, Z) order: psi = 2 pi R A_phi")
  {
    const std::vector<Real> points = {1.6, 0.1, 0.2, 2.0, 2.5, -0.4};
    const auto psi_values = EvaluateAt(psi, points);
    const auto a_values = EvaluateAt(a, points);
    for (size_t i = 0; i < psi_values.extent(0); ++i) {
      CAPTURE(i);
      REQUIRE_THAT(TwoPi * points[3 * i] * a_values(i, 1),
                   WithinRel(psi_values(i, 0), pcms::fusion::test::EvalTol));
    }
  }

  SECTION("(R, phi, Z) is right-handed: B_R = -dA_phi/dZ")
  {
    // The axisymmetric part has no phi derivative, so this holds exactly for
    // a right-handed system and with the opposite sign otherwise.
    const pcms::fusion::Options equilibrium{.part =
                                              pcms::fusion::Part::Equilibrium};
    auto a_eq = opened->CreateFunction(pcms::fusion::Quantity::VectorPotential,
                                       equilibrium);
    auto b_eq = opened->CreateFunction(pcms::fusion::Quantity::MagneticField,
                                       equilibrium);
    const Real r = 2.0, z = 0.3, dz = 1e-4;
    const auto a_values = EvaluateAt(a_eq, {r, 0.0, z + dz, r, 0.0, z - dz});
    const auto b_values = EvaluateAt(b_eq, {r, 0.0, z});
    const Real dadz = (a_values(0, 1) - a_values(1, 1)) / (2.0 * dz);
    // The central difference is accurate to O(dz^2), far below dz.
    REQUIRE_THAT(b_values(0, 0), WithinRel(-dadz, dz));
  }

  SECTION("options reach Fusion-IO: the equilibrium part is axisymmetric")
  {
    auto psi_eq =
      opened->CreateFunction(pcms::fusion::Quantity::PoloidalFlux,
                             {.part = pcms::fusion::Part::Equilibrium});
    const std::vector<Real> points = {1.6, 0.1, 0.2, 1.6, 2.5, 0.2};
    const auto total = EvaluateAt(psi, points);
    const auto equilibrium = EvaluateAt(psi_eq, points);
    REQUIRE_THAT(equilibrium(1, 0),
                 WithinRel(equilibrium(0, 0), pcms::fusion::test::ExactTol));
    // The perturbation in the total varies with phi.
    REQUIRE_FALSE(total(1, 0) == total(0, 0));
  }

  SECTION("evaluators created from one bound source share its search")
  {
    const std::vector<Real> points = {1.6, 0.1, 0.2, 2.0, 2.5, -0.4};
    const auto bound = pcms::fusion::test::Bind(*opened->GetGeometry(), points);
    auto psi_eq =
      opened->CreateFunction(pcms::fusion::Quantity::PoloidalFlux,
                             {.part = pcms::fusion::Part::Equilibrium});
    auto b = opened->CreateFunction(pcms::fusion::Quantity::MagneticField);
    for (const auto* f : {&psi, &psi_eq, &b}) {
      const auto shared = pcms::fusion::test::EvaluateWith(
        *f->GetSpace().CreatePointEvaluator<Real>(bound), *f);
      const auto separate = EvaluateAt(*f, points);
      for (size_t i = 0; i < 2; ++i) {
        for (size_t c = 0; c < shared.extent(1); ++c) {
          CAPTURE(f->GetName(), i, c);
          REQUIRE(shared(i, c) == separate(i, c));
        }
      }
    }
  }

  SECTION("a bound source rebinds in place and keeps evaluating correctly")
  {
    const std::vector<Real> first = {1.6, 0.1, 0.2, 2.0, 2.5, -0.4};
    const std::vector<Real> second = {1.3,  0.0, 0.4, 1.6, 0.7,
                                      -0.6, 2.0, 2.5, 0.1};
    const auto& geometry = *opened->GetGeometry();
    auto bound = pcms::fusion::test::Bind(geometry, first);
    const auto* storage = bound.get();
    const auto coords = pcms::fusion::test::CreateDeviceCoordinateView(
      second, geometry.GetCoordinateSystem(), 3);
    bound = geometry.Rebind(std::move(bound), coords.coordinate_view);
    REQUIRE(bound.get() == storage);
    const auto rebound = pcms::fusion::test::EvaluateWith(
      *psi.GetSpace().CreatePointEvaluator<Real>(bound), psi);
    const auto fresh = EvaluateAt(psi, second);
    for (size_t i = 0; i < 3; ++i) {
      CAPTURE(i);
      REQUIRE(rebound(i, 0) == fresh(i, 0));
    }
  }

  SECTION("values match direct fusion-io evaluation")
  {
    const pcms::fusion::Options options{.timeslice = 1,
                                        .part = pcms::fusion::Part::Perturbed};
    fio_option_list fio_options;
    source->Get().get_field_options(&fio_options);
    fio_options.set_option(FIO_TIMESLICE, 1);
    fio_options.set_option(FIO_PART, FIO_PERTURBED_ONLY);
    const std::vector<Real> points = {1.3, 0.0, 0.4, 1.6, 0.7, -0.6,
                                      2.0, 2.5, 0.1, 2.2, 4.0, -0.3};
    for (const auto quantity : {pcms::fusion::Quantity::PoloidalFlux,
                                pcms::fusion::Quantity::MagneticField}) {
      CAPTURE(pcms::fusion::Name(quantity));
      const auto values =
        EvaluateAt(opened->CreateFunction(quantity, options), points);
      const auto field = source->GetField(quantity, fio_options);
      for (size_t i = 0; i < values.extent(0); ++i) {
        Real expected[3];
        REQUIRE(field->eval(&points[3 * i], expected) == FIO_SUCCESS);
        for (int c = 0; c < field->dimension(); ++c) {
          CAPTURE(i, c);
          // The absolute floor covers components near zero.
          REQUIRE_THAT(values(i, c),
                       WithinRel(expected[c], pcms::fusion::test::ExactTol) ||
                         WithinAbs(expected[c], pcms::fusion::test::ExactTol));
        }
      }
    }
  }
}

namespace
{

// A source reporting Cartesian geometry; nothing else is used.
class CartesianSource final : public fio_source
{
public:
  int open(const char*) override { return FIO_SUCCESS; }
  int close() override { return FIO_SUCCESS; }
  int get_field_options(fio_option_list*) const override { return FIO_SUCCESS; }
  int get_field(const field_type, fio_field**, const fio_option_list*) override
  {
    return FIO_UNSUPPORTED;
  }
  int get_available_fields(fio_field_list*) const override
  {
    return FIO_SUCCESS;
  }
  int get_int_parameter(const parameter_type t, int* p) const override
  {
    if (t != FIO_GEOMETRY) {
      return FIO_UNSUPPORTED;
    }
    *p = FIO_CARTESIAN;
    return FIO_SUCCESS;
  }
};

} // namespace

TEST_CASE("Fusion-IO evaluation errors")
{
  const auto source =
    pcms::fusion::Open(pcms::fusion::Format::GEQDSK, GeqdskFile);
  auto psi = source->CreateFunction(pcms::fusion::Quantity::PoloidalFlux);

  // geqdsk sources locate points only under FILL; evaluation reports the
  // points outside under ERROR.
  REQUIRE_THROWS_WITH(EvaluateAt(psi, {50.0, 0.0, 0.0}),
                      ContainsSubstring("outside the source's domain"));
  REQUIRE_THROWS_WITH(source->CreateFunction(pcms::fusion::Quantity::Viscosity),
                      ContainsSubstring("\"viscosity\" is not a quantity") &&
                        ContainsSubstring("poloidal flux"));
  REQUIRE_THROWS_WITH(psi.GetDOFHolderData(),
                      ContainsSubstring("no DOFAccess"));
  REQUIRE_THROWS_WITH(psi.GetSpace().CreateFunction<Real>("psi"),
                      ContainsSubstring("does not name a quantity"));
  REQUIRE_THROWS_WITH(
    psi.GetSpace().CreateFunction<Real>(
      {.name = "psi"}, std::make_unique<pcms::detail::SimpleFieldData<Real>>(
                         psi.GetSpace().GetLayout(), pcms::ValueBasis{})),
    ContainsSubstring("is not a Fusion-IO quantity"));
  REQUIRE_THROWS_WITH(pcms::fusion::detail::OpenFusionIOSource(
                        pcms::fusion::Format::GEQDSK, "missing"),
                      ContainsSubstring("could not open"));
  REQUIRE_THROWS_WITH(
    pcms::fusion::detail::FusionIOSource(
      pcms::fusion::Format::M3DC1,
      pcms::fusion::detail::FusionIOSourcePtr(new CartesianSource)),
    ContainsSubstring("cylindrical geometry"));

  // Fusion-IO writes one row per query point.
  const auto evaluator =
    psi.GetSpace().CreatePointEvaluator<Real>(pcms::fusion::test::Bind(
      *source->GetGeometry(), {1.8, 0.0, 0.1, 2.0, 0.0, 0.1}));
  Kokkos::View<Real**, DeviceMemorySpace> short_out("short_out", 1, 1);
  REQUIRE_THROWS_WITH(
    evaluator->Evaluate(psi, pcms::fusion::test::TagLike(psi, short_out)),
    ContainsSubstring("but must be [2][1]"));

  // Spaces of different sources do not share bound sources or fields.
  const auto other =
    pcms::fusion::Open(pcms::fusion::Format::GEQDSK, GeqdskFile);
  auto other_psi = other->CreateFunction(pcms::fusion::Quantity::PoloidalFlux);
  REQUIRE_THROWS_WITH(
    other_psi.GetSpace().CreatePointEvaluator<Real>(
      pcms::fusion::test::Bind(*source->GetGeometry(), {1.8, 0.0, 0.1})),
    ContainsSubstring("another geometry"));
  const auto other_evaluator = other_psi.GetSpace().CreatePointEvaluator<Real>(
    pcms::fusion::test::Bind(*other->GetGeometry(), {1.8, 0.0, 0.1}));
  Kokkos::View<Real**, DeviceMemorySpace> out("out", 1, 1);
  REQUIRE_THROWS_WITH(
    other_evaluator->Evaluate(psi, pcms::fusion::test::TagLike(psi, out)),
    ContainsSubstring("not a field of the function space"));
}

TEST_CASE("Fusion-IO FILL finds the points the domain probe evaluates")
{
  // M3D-C1 sources locate points with a mesh search instead of evaluating
  // the probe, and geqdsk sources evaluate it: both must find the points
  // where the probe evaluates, here on a grid across the domain boundary.
  const auto [format, file, r0, r1, z0, z1] =
    GENERATE(table<pcms::fusion::Format, std::string, Real, Real, Real, Real>(
      {{pcms::fusion::Format::M3DC1, M3DC1File, 0.8, 2.8, -1.6, 1.6},
       {pcms::fusion::Format::GEQDSK, GeqdskFile, 0.5, 3.0, -2.0, 2.0}}));
  CAPTURE(file);
  auto source = pcms::fusion::detail::OpenFusionIOSource(format, file);
  const auto opened =
    pcms::fusion::Open(format, file, pcms::fusion::Evaluation::FusionIO);
  auto b = opened->CreateFunction(pcms::fusion::Quantity::MagneticField);
  constexpr int N = 24;
  std::vector<Real> points;
  for (int j = 0; j <= N; ++j) {
    for (int i = 0; i <= N; ++i) {
      points.insert(points.end(),
                    {r0 + (r1 - r0) * i / N, 0.4 * j, z0 + (z1 - z0) * j / N});
    }
  }
  const size_t n = points.size() / 3;
  std::vector<pcms::LO> outside;
  std::vector<Real> probe_values(3);
  for (size_t i = 0; i < n; ++i) {
    if (source->DomainProbe().eval(&points[3 * i], probe_values.data()) ==
        FIO_OUT_OF_BOUNDS) {
      outside.push_back(static_cast<pcms::LO>(i));
    }
  }
  REQUIRE(!outside.empty());
  REQUIRE(outside.size() < n);

  constexpr Real Fill = -7.0;
  const auto evaluator =
    b.GetSpace().CreatePointEvaluator<Real>(pcms::fusion::test::Bind(
      *opened->GetGeometry(), points, {pcms::OutOfBoundsMode::FILL, Fill}));
  const auto filled = Kokkos::create_mirror_view_and_copy(
    HostMemorySpace(), evaluator->FilledPoints());
  REQUIRE(std::vector<pcms::LO>(filled.data(),
                                filled.data() + filled.extent(0)) == outside);
  const auto host = pcms::CopyToHost(evaluator->Evaluate(b));
  const auto values = host.GetValues();
  for (const pcms::LO i : outside) {
    REQUIRE(values(i, 0) == Fill);
  }
}

TEST_CASE("Fusion-IO gradients")
{
  SECTION("M3D-C1: the equilibrium field is the curl of the flux")
  {
    const auto source =
      pcms::fusion::Open(pcms::fusion::Format::M3DC1, M3DC1File,
                         pcms::fusion::Evaluation::FusionIO);
    const pcms::fusion::Options equilibrium{.part =
                                              pcms::fusion::Part::Equilibrium};
    auto psi =
      source->CreateFunction(pcms::fusion::Quantity::PoloidalFlux, equilibrium);
    auto b = source->CreateFunction(pcms::fusion::Quantity::MagneticField,
                                    equilibrium);
    // Axisymmetric, so B_R = -dpsi/dZ / (2 pi R) and B_Z = dpsi/dR / (2 pi R)
    // for the total flux psi, and the toroidal derivative vanishes.
    const std::vector<Real> points = {1.6,  0.1, 0.2, 2.0, 2.5,
                                      -0.4, 1.3, 4.0, 0.5};
    const auto grad = EvaluateGradientAt(psi, points);
    const auto b_values = EvaluateAt(b, points);
    for (size_t i = 0; i < grad.extent(0); ++i) {
      const Real r = points[3 * i];
      CAPTURE(i);
      REQUIRE_THAT(-grad(i, 2) / (TwoPi * r),
                   WithinRel(b_values(i, 0), pcms::fusion::test::EvalTol));
      REQUIRE_THAT(grad(i, 0) / (TwoPi * r),
                   WithinRel(b_values(i, 2), pcms::fusion::test::EvalTol));
      REQUIRE_THAT(grad(i, 1), WithinAbs(0.0, pcms::fusion::test::ExactTol));
    }
    // Fusion-IO provides the derivatives of B, but the package does not
    // evaluate the gradients of vectors yet.
    REQUIRE(b.GetSpace().Supports(pcms::DifferentialOperator::Gradient));
    REQUIRE_THROWS_WITH(
      b.GetSpace().CreatePointEvaluator<Real>(
        pcms::fusion::test::Bind(*source->GetGeometry(), points),
        pcms::DifferentialOperator::Gradient),
      ContainsSubstring("more than one component are not supported"));
  }

  SECTION("geqdsk: the gradient matches finite differences of the flux")
  {
    auto psi = pcms::fusion::Open(pcms::fusion::Format::GEQDSK, GeqdskFile)
                 ->CreateFunction(pcms::fusion::Quantity::PoloidalFlux);
    // Inside a grid cell: Fusion-IO's bicubic interpolant of the geqdsk grid
    // is not differentiable across grid lines, where the finite difference
    // would straddle two cells.
    const Real r = 1.9, phi = 0.7, z = 0.263, h = 1e-5;
    const auto grad = EvaluateGradientAt(psi, {r, phi, z});
    const auto values = EvaluateAt(
      psi, {r + h, phi, z, r - h, phi, z, r, phi, z + h, r, phi, z - h});
    // The central differences are accurate to O(h^2) relative to the gradient.
    REQUIRE_THAT(grad(0, 0),
                 WithinRel((values(0, 0) - values(1, 0)) / (2.0 * h), 1e-6));
    REQUIRE_THAT(grad(0, 2),
                 WithinRel((values(2, 0) - values(3, 0)) / (2.0 * h), 1e-6));
    REQUIRE_THAT(grad(0, 1), WithinAbs(0.0, pcms::fusion::test::ExactTol));
  }

  SECTION("M3D-C1: the flux gradient interpolates onto a grid")
  {
    const auto source =
      pcms::fusion::Open(pcms::fusion::Format::M3DC1, M3DC1File,
                         pcms::fusion::Evaluation::FusionIO);
    const pcms::fusion::Options equilibrium{.part =
                                              pcms::fusion::Part::Equilibrium};
    auto psi =
      source->CreateFunction(pcms::fusion::Quantity::PoloidalFlux, equilibrium);
    auto b = source->CreateFunction(pcms::fusion::Quantity::MagneticField,
                                    equilibrium);

    // A grid in (R, theta, Z) inside the M3D-C1 domain.
    pcms::UniformGrid<3> grid;
    grid.bot_left = {1.5, 0.0, -0.3};
    grid.edge_length = {0.4, 1.0, 0.6};
    grid.divisions = {3, 2, 3};
    const auto target = pcms::uniform_grid::CreateGeometry(
      grid, pcms::csys::CreateCylindricalRThetaZ());
    auto value_space = pcms::CreateLagrangeSpace(target, 1, 1);
    auto vector_space = pcms::CreateLagrangeSpace(target, 1, 3);
    auto psi_t = value_space->CreateFunction<Real>("psi");
    const auto& system = target->GetCoordinateSystem();
    auto grad_psi_t = vector_space->CreateFunction<Real>(
      "grad psi", pcms::ValueBasis{system, pcms::ComponentScaling::Physical,
                                   pcms::values::Covector});
    auto b_t = vector_space->CreateFunction<Real>(
      "B", pcms::ValueBasis{system, pcms::ComponentScaling::Physical,
                            pcms::values::Vector});

    pcms::CreateInterpolator<Real>(psi.GetSpacePtr(), value_space)
      ->Apply(psi, psi_t);
    pcms::CreateInterpolator<Real>(pcms::Gradient(psi.GetSpacePtr()),
                                   vector_space)
      ->Apply(psi, grad_psi_t);
    pcms::CreateInterpolator<Real>(b.GetSpacePtr(), vector_space)
      ->Apply(b, b_t);
#ifdef PCMS_ENABLE_UNITS
    // Ensure that a transfer into a field of other units throws
    auto b_pa = vector_space->CreateFunction<Real>(
      "B", {.system = system,
            .scaling = pcms::ComponentScaling::Physical,
            .variance = pcms::values::Vector,
            .units = pcms::Units::Parse("Pa")});
    REQUIRE_THROWS(pcms::CreateInterpolator<Real>(b.GetSpacePtr(), vector_space)
                     ->Apply(b, b_pa));
#endif

    // Axisymmetric: B_R = -dpsi/dZ / (2 pi R), B_Z = dpsi/dR / (2 pi R).
    const auto coords = pcms::fusion::test::CopyCoordinatesToHost(
      value_space->GetLayout()->GetDOFHolderCoordinates().GetValues());
    const auto grad = grad_psi_t.GetDOFHolderDataHost().GetValues();
    const auto field = b_t.GetDOFHolderDataHost().GetValues();
    REQUIRE(coords.extent(0) == 4 * 3 * 4);
    for (size_t i = 0; i < coords.extent(0); ++i) {
      const Real r = coords(i, 0);
      CAPTURE(i, r, coords(i, 1), coords(i, 2));
      REQUIRE_THAT(-grad(i, 2) / (TwoPi * r),
                   WithinRel(field(i, 0), pcms::fusion::test::EvalTol));
      REQUIRE_THAT(grad(i, 0) / (TwoPi * r),
                   WithinRel(field(i, 2), pcms::fusion::test::EvalTol));
      REQUIRE_THAT(grad(i, 1), WithinAbs(0.0, pcms::fusion::test::ExactTol));
    }
  }

  SECTION("gradients are re-expressed in Cartesian components")
  {
    const auto source =
      pcms::fusion::Open(pcms::fusion::Format::M3DC1, M3DC1File,
                         pcms::fusion::Evaluation::FusionIO);
    auto psi = source->CreateFunction(pcms::fusion::Quantity::PoloidalFlux);
    const Real r = 1.7, phi = 2.2, z = 0.3;
    const auto cyl = EvaluateGradientAt(psi, {r, phi, z});
    // natural components: the physical phi component is d/dphi / R
    const Real expected[3] = {
      cyl(0, 0) * std::cos(phi) - cyl(0, 1) / r * std::sin(phi),
      cyl(0, 0) * std::sin(phi) + cyl(0, 1) / r * std::cos(phi), cyl(0, 2)};
    // The points are mapped to the source's (R, phi, Z) by the mapped space,
    // and the gradient is its operator or an operator source over it.
    const auto coords = pcms::fusion::test::CreateDeviceCoordinateView(
      {r * std::cos(phi), r * std::sin(phi), z}, pcms::csys::CreateCartesian(3),
      3);
    const auto mapped = pcms::CreateMappedSpace(
      psi.GetSpacePtr(), pcms::CreateCartesianToCylindrical());
    const auto bound = mapped->GetGeometry()->Bind(coords.coordinate_view);
    std::vector<std::unique_ptr<pcms::PointEvaluator<Real>>> evaluators;
    evaluators.push_back(mapped->CreatePointEvaluator<Real>(
      bound, pcms::DifferentialOperator::Gradient));
    evaluators.push_back(
      pcms::Gradient(mapped)->CreatePointEvaluator<Real>(bound));
    for (const auto& evaluator : evaluators) {
      const ValueBasis basis =
        evaluator->OutputBasis(psi.GetData().GetValueBasis());
      // Cartesian components: natural and physical are the same numbers, and
      // the mapped space reports natural ones.
      REQUIRE(basis.Rank() == 1);
      REQUIRE(*basis.system == *pcms::csys::CreateCartesian(3));
      const auto host = pcms::fusion::test::EvaluateWith(*evaluator, psi);
      for (int c = 0; c < 3; ++c) {
        CAPTURE(c);
        REQUIRE_THAT(host(0, c),
                     WithinRel(expected[c], pcms::fusion::test::EvalTol) ||
                       WithinAbs(expected[c], pcms::fusion::test::ExactTol));
      }
    }
  }
}

namespace
{

// A synthetic GPEC case in a temporary directory: the equilibrium field
// (gpec_eqbrzphi_n1.out) on a 12 x 12 R-Z grid, and the total perturbation
// (gpec_brzphi_n1.out, n = 1) on a 6 x 6 grid inside it. Values are linear
// in the sum of the grid indices.
class GpecCase
{
public:
  GpecCase()
    : dir_(std::filesystem::temp_directory_path() /
           ("pcms_fusion_gpec_" + std::to_string(::getpid())))
  {
    std::filesystem::create_directories(dir_);
    Write("gpec_eqbrzphi_n1.out", 12, 1.0, -0.55, false);
    Write("gpec_brzphi_n1.out", 6, 1.3, -0.25, true);
  }
  GpecCase(const GpecCase&) = delete;
  GpecCase& operator=(const GpecCase&) = delete;
  ~GpecCase() { std::filesystem::remove_all(dir_); }

  [[nodiscard]] std::string Dir() const { return dir_.string(); }

private:
  // n x n points spaced 0.1 from (r0, z0): (B_R, B_Z, B_phi), complex for the
  // perturbation
  void Write(const std::string& name, int n, Real r0, Real z0,
             bool perturbation) const
  {
    std::ofstream out(dir_ / name);
    out << " GPEC: synthetic\n v0\n \n   n  =     1\n   nr =   " << n
        << "  nz =   " << n << "\n \n  l r z b\n";
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        const Real u = i + j;
        out << "0 " << r0 + 0.1 * i << " " << z0 + 0.1 * j;
        if (perturbation) {
          out << " " << 0.01 * u << " " << 0.002 * u << " " << 0.02 << " "
              << -0.01 * u << " " << 0.03 - 0.001 * u << " " << 0.005 * u
              << "\n";
        } else {
          out << " " << 0.1 + 0.01 * u << " " << -0.2 + 0.03 * u << " "
              << 2.0 - 0.05 * u << "\n";
        }
      }
    }
  }

  std::filesystem::path dir_;
};

} // namespace

TEST_CASE("GPEC parts have domains of their own")
{
  using pcms::fusion::Part;
  const GpecCase gpec;
  const auto source =
    pcms::fusion::Open(pcms::fusion::Format::GPEC, gpec.Dir());
  auto oracle = pcms::fusion::detail::OpenFusionIOSource(
    pcms::fusion::Format::GPEC, gpec.Dir());
  // the middle point is inside the equilibrium's grid, outside the
  // perturbation's
  const std::vector<Real> points = {1.5,  0.3, 0.02, 1.2, 0.3,
                                    0.02, 1.6, 1.0,  -0.1};
  constexpr Real Fill = -7.0;
  const auto evaluate = [&](Part part, const std::vector<pcms::LO>& missing) {
    CAPTURE(static_cast<int>(part));
    auto b = source->CreateFunction(pcms::fusion::Quantity::MagneticField,
                                    {.part = part});
    const auto bound = pcms::fusion::test::Bind(
      *b.GetSpace().GetGeometry(), points, {pcms::OutOfBoundsMode::FILL, Fill});
    const auto host_missing = Kokkos::create_mirror_view_and_copy(
      HostMemorySpace(), bound->MissingPoints());
    REQUIRE(std::vector<pcms::LO>(host_missing.data(),
                                  host_missing.data() +
                                    host_missing.extent(0)) == missing);
    const auto values = pcms::fusion::test::EvaluateWith(
      *b.GetSpace().CreatePointEvaluator<Real>(bound), b);
    fio_option_list options;
    oracle->Get().get_field_options(&options);
    options.set_option(FIO_PART, part == Part::Total ? FIO_TOTAL
                                 : part == Part::Perturbed
                                   ? FIO_PERTURBED_ONLY
                                   : FIO_EQUILIBRIUM_ONLY);
    const auto field =
      oracle->GetField(pcms::fusion::Quantity::MagneticField, options);
    for (size_t i = 0; i < 3; ++i) {
      CAPTURE(i);
      Real expected[3] = {0., 0., 0.};
      const bool inside =
        std::ranges::find(missing, static_cast<pcms::LO>(i)) == missing.end();
      REQUIRE((field->eval(&points[3 * i], expected) == FIO_SUCCESS) == inside);
      for (size_t c = 0; c < 3; ++c) {
        REQUIRE(values(i, c) == (inside ? expected[c] : Fill));
      }
    }
    return b;
  };
  const auto total = evaluate(Part::Total, {1});
  const auto perturbed = evaluate(Part::Perturbed, {1});
  const auto equilibrium = evaluate(Part::Equilibrium, {});
  REQUIRE(total.GetSpace().GetGeometry() == source->GetGeometry());
  REQUIRE(equilibrium.GetSpace().GetGeometry() != source->GetGeometry());
  REQUIRE(perturbed.GetSpace().GetGeometry() != source->GetGeometry());
  // a sum of the parts is on the total's domain
  const std::shared_ptr<const pcms::fusion::Source> shared = source;
  REQUIRE(pcms::fusion::CreateSum(pcms::fusion::Quantity::MagneticField,
                                  {{shared, {.part = Part::Equilibrium}},
                                   {shared, {.part = Part::Perturbed}, 2.}})
            .GetSpace()
            .GetGeometry() == source->GetGeometry());
  // the vacuum perturbation (time slice 0) is not in the case
  REQUIRE_THROWS_AS(
    source->CreateFunction(pcms::fusion::Quantity::MagneticField,
                           {.timeslice = 0, .part = Part::Perturbed}),
    pcms::fusion::FileError);
  // under ERROR evaluation reports the point outside
  REQUIRE_THROWS_WITH(EvaluateAt(total, points),
                      ContainsSubstring("outside the source's domain"));
}

TEST_CASE("M3D-C1 slice times are read from the file's metadata")
{
  // time_000 has a time but no mesh, time_002 neither, and there is no
  // time_001
  const auto path = std::filesystem::temp_directory_path() /
                    ("pcms_fusion_times_" + std::to_string(::getpid()) + ".h5");
  {
    const hid_t file =
      H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    REQUIRE(file >= 0);
    for (const auto& [name, time] :
         {std::pair<const char*, Real>{"equilibrium", 0.},
          std::pair<const char*, Real>{"time_000", 2.5}}) {
      const hid_t group =
        H5Gcreate2(file, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
      const hid_t space = H5Screate(H5S_SCALAR);
      const hid_t attribute = H5Acreate2(group, "time", H5T_NATIVE_DOUBLE,
                                         space, H5P_DEFAULT, H5P_DEFAULT);
      REQUIRE(H5Awrite(attribute, H5T_NATIVE_DOUBLE, &time) >= 0);
      H5Aclose(attribute);
      H5Sclose(space);
      H5Gclose(group);
    }
    H5Gclose(
      H5Gcreate2(file, "time_002", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
    H5Fclose(file);
  }
  using pcms::fusion::detail::ReadM3DC1SliceTime;
  REQUIRE(ReadM3DC1SliceTime(path, 0) == 2.5);
  REQUIRE(ReadM3DC1SliceTime(path, -1) == 0.);
  REQUIRE_FALSE(ReadM3DC1SliceTime(path, 1).has_value());
  REQUIRE_FALSE(ReadM3DC1SliceTime(path, 2).has_value());
  std::filesystem::remove(path);
  REQUIRE_THROWS_AS(ReadM3DC1SliceTime(path, 0), pcms::fusion::FileError);

  // the example's times are 1.x's
  auto oracle = pcms::fusion::detail::OpenFusionIOSource(
    pcms::fusion::Format::M3DC1, M3DC1File);
  for (const auto evaluation :
       {pcms::fusion::Evaluation::FusionIO, pcms::fusion::Evaluation::Native}) {
#ifndef PCMS_FUSION_ENABLE_NATIVE
    if (evaluation == pcms::fusion::Evaluation::Native) {
      continue;
    }
#endif
    const auto times =
      pcms::fusion::Open(pcms::fusion::Format::M3DC1, M3DC1File, evaluation)
        ->Times();
    REQUIRE(times.size() == 2);
    for (int i = 0; i < 2; ++i) {
      Real expected = 0.;
      REQUIRE(oracle->Get().get_slice_time(i, &expected) == FIO_SUCCESS);
      REQUIRE(times[i] == expected);
    }
    REQUIRE(times[1] > 0.);
  }
}
