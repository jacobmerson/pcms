#include "pcms/fusion/fusion.hpp"
#include "quantity.hpp"
#include <pcms/utility/assert.hpp>

namespace pcms::fusion
{

std::shared_ptr<Source> Open(Format /*format*/, const std::string& /*path*/,
                             std::optional<Evaluation> /*evaluation*/)
{
  throw UnsupportedError(
    "pcms::fusion::Open: Fusion-IO was built without Fusion-IO 1.x "
    "(PCMS_FUSION_ENABLE_WRAPPED)");
}

namespace detail
{

pcms::Function<Real> CreateSourceSum(Quantity /*quantity*/,
                                     const std::vector<SumTerm>& /*terms*/)
{
  throw UnsupportedError(
    "pcms::fusion::CreateSum: the source does not sum quantities");
}

} // namespace detail

} // namespace pcms::fusion
