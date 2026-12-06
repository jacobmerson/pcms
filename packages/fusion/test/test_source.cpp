#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <pcms/fusion/fusion.hpp>
#include <pcms/field/query_points.hpp>
#include <pcms/utility/coordinate_systems/cylindrical.hpp>
#include "quantity.hpp"
#include "test_utils.hpp"
#include <algorithm>
#include <numbers>
#include <string>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using pcms::fusion::Quantity;
using pcms::fusion::Real;
using pcms::fusion::test::EvaluateAt;

namespace
{

const std::string GeqdskFile =
  std::string(PCMS_FUSION_TEST_DATA_DIR) + "/geqdsk/g158115.04701";
const std::string M3DC1File =
  std::string(PCMS_FUSION_TEST_DATA_DIR) + "/m3dc1/C1.h5";

// Points inside the example M3D-C1 domain, (R, phi, Z) row-major.
const std::vector<Real> M3DC1Points = {1.6, 0.1, 0.2, 2.0, 2.5, -0.4};

int ComponentsOf(const pcms::fusion::Source& source, Quantity quantity)
{
  const auto quantities = source.Quantities();
  const auto found = std::ranges::find(quantities, quantity,
                                       &pcms::fusion::QuantityInfo::quantity);
  return found == quantities.end() ? 0 : found->num_components;
}

} // namespace

TEST_CASE("pcms::fusion quantity names are Fusion-IO's")
{
  REQUIRE(pcms::fusion::Name(Quantity::MagneticField) == "magnetic field");
  REQUIRE(pcms::fusion::Name(Quantity::PoloidalFluxNorm) ==
          "normalized poloidal flux");
  REQUIRE(pcms::fusion::Name(Quantity::BootstrapCurrent) == "JpdotB");
}

TEST_CASE("pcms::fusion quantities are primal, with units where known")
{
  const auto b = pcms::fusion::detail::Metadata(Quantity::MagneticField);
  REQUIRE(b.name == "magnetic field");
  REQUIRE(b.duality == pcms::Duality::Primal);
  const auto b_units =
    pcms::fusion::detail::QuantityBasis(Quantity::MagneticField,
                                        pcms::csys::CreateCylindricalRThetaZ())
      .units;
  REQUIRE(b_units.has_value());
  REQUIRE(b_units->ToString() == pcms::Units::Parse("T").ToString());
  REQUIRE(pcms::fusion::detail::Metadata(Quantity::PoloidalFlux).duality ==
          pcms::Duality::Primal);
  REQUIRE_FALSE(
    pcms::fusion::detail::QuantityBasis(Quantity::PoloidalFlux, nullptr).units);
}

TEST_CASE("pcms::fusion::Open describes an M3D-C1 source")
{
  const auto source =
    pcms::fusion::Open(pcms::fusion::Format::M3DC1, M3DC1File);

  REQUIRE(ComponentsOf(*source, Quantity::MagneticField) == 3);
  REQUIRE(ComponentsOf(*source, Quantity::PoloidalFlux) == 1);
  REQUIRE(source->Times().size() == 2);
  REQUIRE_THAT(
    source->GetGeometry()->GetCoordinateSystem()->PeriodicAxes().front().length,
    WithinRel(2 * std::numbers::pi, 1e-14));

  // The magnetic axis lies inside the domain.
  const auto axis_r = source->EvaluateSeries(
    pcms::fusion::Series::MagneticAxisR, source->Times()[0]);
  REQUIRE(axis_r.has_value());
  REQUIRE(*axis_r > 1.0);
  REQUIRE(*axis_r < 2.5);
}

TEST_CASE("pcms::fusion::Open functions share the source's geometry")
{
  const auto source =
    pcms::fusion::Open(pcms::fusion::Format::M3DC1, M3DC1File);
  const pcms::fusion::Options options{.timeslice = 1,
                                      .part = pcms::fusion::Part::Perturbed};
  const auto b = source->CreateFunction(Quantity::MagneticField, options);
  const auto psi = source->CreateFunction(Quantity::PoloidalFlux, options);
  const auto p = source->CreateFunction(Quantity::TotalPressure, options);
  REQUIRE(b.GetName() == "magnetic field");
  REQUIRE(b.GetData().GetValueBasis().units->ToString() ==
          pcms::Units::Parse("T").ToString());
  REQUIRE(b.GetMetadata().duality == pcms::Duality::Primal);
  REQUIRE(b.GetLayout().GetNumComponents() == 3);
  REQUIRE(b.GetSpace().GetGeometry() == source->GetGeometry());
  REQUIRE(psi.GetSpace().GetGeometry() == source->GetGeometry());
  // a space per representation: the scalars share one
  REQUIRE(&psi.GetSpace() == &p.GetSpace());
  REQUIRE(&psi.GetSpace() != &b.GetSpace());
  REQUIRE(psi.GetSpace().Supports(pcms::DifferentialOperator::Gradient));

  // One binding serves every quantity of the source, and evaluates as a
  // binding of each function's own does.
  pcms::QueryPoints query(source->GetGeometry());
  const auto coords = pcms::fusion::test::CreateDeviceCoordinateView(
    M3DC1Points, source->GetGeometry()->GetCoordinateSystem(), 3);
  query.Locate(coords.coordinate_view);
  for (const auto* f : {&b, &psi}) {
    const int n = f->GetLayout().GetNumComponents();
    const auto host = pcms::CopyToHost(query.Evaluate(*f));
    const auto shared = host.GetValues();
    const auto separate = EvaluateAt(*f, M3DC1Points);
    for (size_t i = 0; i < 2; ++i) {
      for (int c = 0; c < n; ++c) {
        REQUIRE(shared(i, c) == separate(i, c));
      }
    }
  }
}

TEST_CASE("pcms::fusion::Open reports derivatives Fusion-IO provides")
{
  const auto geqdsk =
    pcms::fusion::Open(pcms::fusion::Format::GEQDSK, GeqdskFile);
  REQUIRE(geqdsk->CreateFunction(Quantity::PoloidalFlux)
            .GetSpace()
            .Supports(pcms::DifferentialOperator::Gradient));
  const auto p = geqdsk->CreateFunction(Quantity::TotalPressure);
  REQUIRE_FALSE(p.GetSpace().Supports(pcms::DifferentialOperator::Gradient));
  REQUIRE_THROWS_WITH(
    pcms::fusion::test::EvaluateGradientAt(p, {1.8, 0.0, 0.1}),
    ContainsSubstring("Gradient is not supported"));
}

TEST_CASE("pcms::fusion phase is a toroidal shift in radians")
{
  // Time slice 1 holds an n = 2 perturbation, so the field depends on phi.
  const auto source =
    pcms::fusion::Open(pcms::fusion::Format::M3DC1, M3DC1File);
  const Real phase = 0.3;
  const auto shifted = source->CreateFunction(
    Quantity::PoloidalFlux,
    {.timeslice = 1, .part = pcms::fusion::Part::Perturbed, .phase = phase});
  const auto unshifted = source->CreateFunction(
    Quantity::PoloidalFlux,
    {.timeslice = 1, .part = pcms::fusion::Part::Perturbed});

  const auto at_phi = EvaluateAt(shifted, {1.6, 0.5, 0.2});
  const auto at_phi_minus_phase =
    EvaluateAt(unshifted, {1.6, 0.5 - phase, 0.2});
  const auto at_phi_unshifted = EvaluateAt(unshifted, {1.6, 0.5, 0.2});
  REQUIRE_THAT(at_phi(0, 0), WithinRel(at_phi_minus_phase(0, 0), 1e-12));
  REQUIRE(at_phi(0, 0) != at_phi_unshifted(0, 0));
}

TEST_CASE("pcms::fusion::Open describes a geqdsk source")
{
  const auto source =
    pcms::fusion::Open(pcms::fusion::Format::GEQDSK, GeqdskFile);

  REQUIRE(source->Times().empty());
  REQUIRE(ComponentsOf(*source, Quantity::MagneticField) == 3);
  // The file's header gives rmaxis = 1.73434.
  const auto axis_r =
    source->EvaluateSeries(pcms::fusion::Series::MagneticAxisR, 0.0);
  REQUIRE(axis_r.has_value());
  REQUIRE_THAT(*axis_r, WithinAbs(1.73434, 1e-5));
}

TEST_CASE("pcms::fusion reports quantities a source does not provide")
{
  const auto source =
    pcms::fusion::Open(pcms::fusion::Format::GEQDSK, GeqdskFile);
  REQUIRE(ComponentsOf(*source, Quantity::Viscosity) == 0);
  REQUIRE_THROWS_WITH(source->CreateFunction(Quantity::Viscosity),
                      ContainsSubstring("viscosity"));
}

TEST_CASE("pcms::fusion functions fill points outside the domain on request")
{
  const auto source =
    pcms::fusion::Open(pcms::fusion::Format::M3DC1, M3DC1File);
  const auto b = source->CreateFunction(Quantity::MagneticField);
  const auto& space = b.GetSpace();
  // The middle point is far outside the domain.
  const std::vector<Real> points = {1.6, 0.1, 0.2, 50.0, 0.0,
                                    0.0, 2.0, 2.5, -0.4};
  const auto coords = pcms::fusion::test::CreateDeviceCoordinateView(
    points, space.GetCoordinateSystem(), 3);
  constexpr Real Fill = -7.0;

  SECTION("fill")
  {
    const auto evaluator =
      space.CreatePointEvaluator<Real>(space.GetGeometry()->Bind(
        coords.coordinate_view, {pcms::OutOfBoundsMode::FILL, Fill}));
    const auto filled = Kokkos::create_mirror_view_and_copy(
      pcms::HostMemorySpace(), evaluator->FilledPoints());
    REQUIRE(filled.extent(0) == 1);
    REQUIRE(filled(0) == 1);

    const auto host = pcms::CopyToHost(evaluator->Evaluate(b));
    const auto values = host.GetValues();
    const auto expected = EvaluateAt(b, {1.6, 0.1, 0.2, 2.0, 2.5, -0.4});
    for (size_t c = 0; c < 3; ++c) {
      REQUIRE(values(0, c) == expected(0, c));
      REQUIRE(values(1, c) == Fill);
      REQUIRE(values(2, c) == expected(1, c));
    }
  }

  SECTION("M3D-C1 sources locate at bind, so ERROR throws there")
  {
    REQUIRE_THROWS_WITH(space.GetGeometry()->Bind(coords.coordinate_view),
                        ContainsSubstring("outside the source's domain"));
  }

  SECTION("nearest boundary is not supported")
  {
    REQUIRE_THROWS_WITH(
      space.GetGeometry()->Bind(coords.coordinate_view,
                                {pcms::OutOfBoundsMode::NEAREST_BOUNDARY}),
      ContainsSubstring("NEAREST_BOUNDARY"));
  }
}

namespace
{

// A grid of (R, phi, Z) points inside the example M3D-C1 domain.
std::vector<Real> M3DC1Grid()
{
  std::vector<Real> points;
  for (int i = 0; i < 5; ++i) {
    for (int k = 0; k < 5; ++k) {
      points.insert(points.end(),
                    {1.3 + 0.2 * i, 0.4 * (i + 5 * k), -0.6 + 0.3 * k});
    }
  }
  return points;
}

} // namespace

TEST_CASE("pcms::fusion::CreateSum sums the weighted terms of a source")
{
  using pcms::fusion::Part;
  using pcms::fusion::test::EvaluateTermsAt;
  using pcms::fusion::test::MaxColumnRelativeDifference;
  const std::shared_ptr<const pcms::fusion::Source> source =
    pcms::fusion::Open(pcms::fusion::Format::M3DC1, M3DC1File);
  const auto points = M3DC1Grid();
  // fio_trace's -m3dc1 C1.h5 -m3dc1 C1.h5 1 1e4 30 and a weighted total
  const std::vector<pcms::fusion::SumTerm> terms = {
    {source, {.timeslice = -1, .part = Part::Perturbed}},
    {source,
     {.timeslice = 1,
      .part = Part::Perturbed,
      .linear_scale = 1e4,
      .phase = 0.5},
     0.5},
    {source, {.timeslice = 1, .linear_scale = 100.}, -2.}};
  SECTION("magnetic field")
  {
    const auto sum = pcms::fusion::CreateSum(Quantity::MagneticField, terms);
    REQUIRE(sum.GetLayout().GetNumComponents() == 3);
    REQUIRE(sum.GetSpace().GetGeometry() == source->GetGeometry());
    REQUIRE(MaxColumnRelativeDifference(
              EvaluateAt(sum, points),
              EvaluateTermsAt(Quantity::MagneticField, terms, points)) < 1e-14);
  }
  SECTION("poloidal flux and its gradient")
  {
    const auto sum = pcms::fusion::CreateSum(Quantity::PoloidalFlux, terms);
    for (const auto op : {pcms::DifferentialOperator::Value,
                          pcms::DifferentialOperator::Gradient}) {
      REQUIRE(MaxColumnRelativeDifference(
                EvaluateAt(sum, points, op),
                EvaluateTermsAt(Quantity::PoloidalFlux, terms, points, op)) <
              1e-14);
    }
  }
}

TEST_CASE("pcms::fusion::CreateSum of one term is CreateFunction")
{
  const std::shared_ptr<const pcms::fusion::Source> source =
    pcms::fusion::Open(pcms::fusion::Format::M3DC1, M3DC1File);
  const pcms::fusion::Options options{.timeslice = 1, .linear_scale = 10.};
  const auto points = M3DC1Grid();
  const auto sum = EvaluateAt(
    pcms::fusion::CreateSum(Quantity::MagneticField, {{source, options}}),
    points);
  const auto one = EvaluateAt(
    source->CreateFunction(Quantity::MagneticField, options), points);
  const auto doubled = EvaluateAt(
    pcms::fusion::CreateSum(Quantity::MagneticField, {{source, options, 2.}}),
    points);
  for (size_t i = 0; i < one.extent(0); ++i) {
    for (size_t c = 0; c < 3; ++c) {
      REQUIRE(sum(i, c) == one(i, c));
      // native sums scale the coefficients: equal up to round-off
      REQUIRE_THAT(doubled(i, c), WithinRel(2. * one(i, c), 1e-14) ||
                                    WithinAbs(2. * one(i, c), 1e-300));
    }
  }
}

TEST_CASE("pcms::fusion::CreateSum needs the terms of one source")
{
  const std::shared_ptr<const pcms::fusion::Source> m3dc1 =
    pcms::fusion::Open(pcms::fusion::Format::M3DC1, M3DC1File);
  const std::shared_ptr<const pcms::fusion::Source> again =
    pcms::fusion::Open(pcms::fusion::Format::M3DC1, M3DC1File);
  const std::shared_ptr<const pcms::fusion::Source> geqdsk =
    pcms::fusion::Open(pcms::fusion::Format::GEQDSK, GeqdskFile);
  REQUIRE_THROWS_WITH(
    pcms::fusion::CreateSum(Quantity::MagneticField, {{m3dc1}, {geqdsk}}),
    ContainsSubstring("sources on different spaces"));
  REQUIRE_THROWS_WITH(
    pcms::fusion::CreateSum(Quantity::MagneticField, {{m3dc1}, {again}}),
    ContainsSubstring("sources on different spaces"));
  REQUIRE_THROWS_WITH(pcms::fusion::CreateSum(Quantity::MagneticField, {}),
                      ContainsSubstring("no terms"));
}

namespace
{

// Requires `create` to throw an `Error`, which is also a pcms_error.
template <typename Error, typename Create>
void RequireThrowsCategory(const Create& create)
{
  REQUIRE_THROWS_AS(create(), Error);
  REQUIRE_THROWS_AS(create(), pcms::pcms_error);
}

} // namespace

TEST_CASE("pcms::fusion errors name their category")
{
  using pcms::fusion::Format;
  const auto geqdsk = pcms::fusion::Open(Format::GEQDSK, GeqdskFile);
  RequireThrowsCategory<pcms::fusion::InvalidOptionError>(
    [&] { return geqdsk->CreateFunction(Quantity::Viscosity); });
  RequireThrowsCategory<pcms::fusion::InvalidOptionError>(
    [] { return pcms::fusion::CreateSum(Quantity::MagneticField, {}); });
  RequireThrowsCategory<pcms::fusion::UnsupportedError>([] {
    return pcms::fusion::Open(Format::GEQDSK, GeqdskFile,
                              pcms::fusion::Evaluation::Native);
  });
  RequireThrowsCategory<pcms::fusion::FileError>(
    [] { return pcms::fusion::Open(Format::GEQDSK, "missing"); });
  for (const auto evaluation :
       {pcms::fusion::Evaluation::FusionIO, pcms::fusion::Evaluation::Native}) {
#ifndef PCMS_FUSION_ENABLE_NATIVE
    if (evaluation == pcms::fusion::Evaluation::Native) {
      continue;
    }
#endif
    const auto m3dc1 = pcms::fusion::Open(Format::M3DC1, M3DC1File, evaluation);
    // the file has time slices 0 and 1
    RequireThrowsCategory<pcms::fusion::MissingDataError>([&] {
      return m3dc1->CreateFunction(Quantity::MagneticField, {.timeslice = 7});
    });
  }
}

TEST_CASE("pcms::fusion sources reject options they do not take")
{
  using pcms::fusion::Format;
  using pcms::fusion::InvalidOptionError;
  const auto geqdsk = pcms::fusion::Open(Format::GEQDSK, GeqdskFile);
  // geqdsk sources take no options: the defaults, but no explicit phase
  REQUIRE_NOTHROW(geqdsk->CreateFunction(Quantity::PoloidalFlux));
  REQUIRE_THROWS_AS(
    geqdsk->CreateFunction(Quantity::PoloidalFlux, {.phase = 0.5}),
    InvalidOptionError);
  REQUIRE_THROWS_WITH(
    geqdsk->CreateFunction(Quantity::MagneticField, {.phase = 0.5}),
    ContainsSubstring("phase option is not supported") &&
      ContainsSubstring("magnetic field") && ContainsSubstring("geqdsk"));
  const auto wrapped = pcms::fusion::Open(Format::M3DC1, M3DC1File,
                                          pcms::fusion::Evaluation::FusionIO);
  REQUIRE_NOTHROW(
    wrapped->CreateFunction(Quantity::MagneticField,
                            {.timeslice = 1, .linear_scale = 2., .phase = 1.}));
#ifdef PCMS_FUSION_ENABLE_NATIVE
  const auto native = pcms::fusion::Open(Format::M3DC1, M3DC1File,
                                         pcms::fusion::Evaluation::Native);
  REQUIRE_THROWS_AS(
    native->CreateFunction(Quantity::PoloidalFlux,
                           {.species = pcms::fusion::Species::MainIon}),
    InvalidOptionError);
  REQUIRE_THROWS_WITH(native->CreateFunction(Quantity::Density),
                      ContainsSubstring("species"));
  REQUIRE_THROWS_AS(native->CreateFunction(Quantity::Density),
                    InvalidOptionError);
  // phase on every quantity; linear_scale of the equilibrium is ignored, as
  // in 1.x
  REQUIRE_NOTHROW(native->CreateFunction(Quantity::FluidVelocity,
                                         {.timeslice = 1, .phase = 1.}));
  const auto equilibrium = EvaluateAt(
    native->CreateFunction(Quantity::PoloidalFlux,
                           {.part = pcms::fusion::Part::Equilibrium}),
    M3DC1Points);
  const auto scaled =
    EvaluateAt(native->CreateFunction(
                 Quantity::PoloidalFlux,
                 {.part = pcms::fusion::Part::Equilibrium, .linear_scale = 5.}),
               M3DC1Points);
  for (size_t i = 0; i < equilibrium.extent(0); ++i) {
    REQUIRE(scaled(i, 0) == equilibrium(i, 0));
  }
#endif
}
