#ifndef FUSIONIO_SRC_QUANTITY_HPP
#define FUSIONIO_SRC_QUANTITY_HPP

#include "fusionio/fusionio.hpp"
#include "pcms/field/field_metadata.hpp"
#include "pcms/field/value_view.hpp"
#include <memory>

namespace fusionio::detail
{

/// @brief The metadata of a quantity's functions: its Name and Duality::Primal.
[[nodiscard]] pcms::FieldMetadata Metadata(Quantity quantity);

/// @brief The basis of a quantity's values: physical cylindrical components
///        for a vector, and its units where known (a source may override
///        them).
/// @param system the cylindrical system of a vector's components: the source
///        geometry's, with its toroidal period
[[nodiscard]] pcms::ValueBasis QuantityBasis(
  Quantity quantity, std::shared_ptr<const pcms::CoordinateSystem> system);

} // namespace fusionio::detail

#endif // FUSIONIO_SRC_QUANTITY_HPP
