#ifndef PCMS_FUSION_SRC_QUANTITY_HPP
#define PCMS_FUSION_SRC_QUANTITY_HPP

#include "pcms/fusion/fusion.hpp"
#include "pcms/field/field_metadata.hpp"
#include "pcms/field/value_view.hpp"
#include <memory>
#include <vector>

namespace pcms::fusion::detail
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

/// @brief CreateSum of the terms of one source by the source's backend.
/// @throws if the source's backend does not sum quantities
[[nodiscard]] pcms::Function<Real> CreateSourceSum(
  Quantity quantity, const std::vector<SumTerm>& terms);

} // namespace pcms::fusion::detail

#endif // PCMS_FUSION_SRC_QUANTITY_HPP
