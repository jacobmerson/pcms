#include "quantity.hpp"
#include <pcms/utility/assert.hpp>
#include <algorithm>
#include <iterator>
#include <string>

namespace pcms::fusion
{

namespace
{

struct QuantityEntry
{
  Quantity quantity;
  // Fusion-IO 1.x's name of the field type (fio_get_field_name)
  std::string_view name;
  // the units 1.x returns the values in, empty where not certain
  std::string_view units;
};

// TODO: constraints per quantity and space guarantees (design-invariants.md
// §5 Fusion-IO)
constexpr QuantityEntry Quantities[] = {
  {Quantity::Alpha, "alpha", ""},
  {Quantity::ScalarPotential, "scalar potential", "V"},
  {Quantity::TotalPressure, "total pressure", "Pa"},
  {Quantity::PoloidalFlux, "poloidal flux", ""},
  {Quantity::PoloidalFluxNorm, "normalized poloidal flux", ""},
  {Quantity::TotalRadiation, "total radiation", ""},
  {Quantity::Resistivity, "resistivity", ""},
  {Quantity::Viscosity, "viscosity", ""},
  {Quantity::ThermalDiffusivity, "thermal diffusivity", ""},
  {Quantity::BootstrapCurrent, "JpdotB", ""},
  {Quantity::BootstrapCurrentDnDpsi, "JpdotB_dndpsi", ""},
  {Quantity::BootstrapCurrentDteDpsi, "JpdotB_dtedpsi", ""},
  {Quantity::BootstrapCurrentDtiDpsi, "JpdotB_dtidpsi", ""},
  {Quantity::BootstrapCurrentL31, "JpdotB_L31", ""},
  {Quantity::BootstrapCurrentL32, "JpdotB_L32", ""},
  {Quantity::BootstrapCurrentL34, "JpdotB_L34", ""},
  {Quantity::BootstrapCurrentAlpha, "JpdotB_alpha", ""},
  {Quantity::Pressure, "pressure", "Pa"},
  {Quantity::Density, "density", "m^-3"},
  {Quantity::Temperature, "temperature", "eV"},
  {Quantity::ElectricField, "electric field", "V/m"},
  {Quantity::VectorPotential, "vector potential", "T*m"},
  {Quantity::MagneticField, "magnetic field", "T"},
  {Quantity::CurrentDensity, "current density", "A/m^2"},
  {Quantity::FluidVelocity, "fluid velocity", "m/s"},
  {Quantity::Velocity, "velocity", "m/s"},
};

const QuantityEntry& Entry(Quantity quantity)
{
  const auto* found =
    std::find_if(std::begin(Quantities), std::end(Quantities),
                 [quantity](const auto& e) { return e.quantity == quantity; });
  if (found == std::end(Quantities)) {
    throw InvalidOptionError("pcms::fusion: unknown quantity");
  }
  return *found;
}

} // namespace

std::string_view Name(Quantity quantity)
{
  return Entry(quantity).name;
}

pcms::Function<Real> CreateSum(Quantity quantity,
                               const std::vector<SumTerm>& terms)
{
  if (terms.empty()) {
    throw InvalidOptionError("pcms::fusion::CreateSum: no terms");
  }
  for (const auto& term : terms) {
    if (term.source == nullptr) {
      throw InvalidOptionError("pcms::fusion::CreateSum: a term has no source");
    }
    if (term.source != terms.front().source) {
      throw InvalidOptionError(
        "pcms::fusion::CreateSum: sources on different spaces: transfer them "
        "onto a shared space first");
    }
  }
  if (terms.size() == 1 && terms.front().weight == 1) {
    return terms.front().source->CreateFunction(quantity,
                                                terms.front().options);
  }
  return detail::CreateSourceSum(quantity, terms);
}

namespace detail
{

pcms::FieldMetadata Metadata(Quantity quantity)
{
  const QuantityEntry& entry = Entry(quantity);
  return {.name = std::string(entry.name), .duality = pcms::Duality::Primal};
}

pcms::ValueBasis QuantityBasis(
  Quantity quantity, std::shared_ptr<const pcms::CoordinateSystem> system)
{
  pcms::ValueBasis basis;
  // the vectors follow the scalars in Quantity
  if (quantity >= Quantity::ElectricField) {
    basis = pcms::ValueBasis::PhysicalVector(std::move(system));
  }
  const auto units = Entry(quantity).units;
  if (!units.empty()) {
    basis.units = pcms::Units::Parse(units);
  }
  return basis;
}

} // namespace detail

} // namespace pcms::fusion
