#include "pcms/fusion/fusion.hpp"
#include <pcms/utility/assert.hpp>

namespace pcms::fusion
{

std::shared_ptr<Source> Open(Format /*format*/, const std::string& /*path*/,
                             Evaluation /*evaluation*/)
{
  throw pcms::pcms_error(
    "pcms::fusion::Open: Fusion-IO was built without Fusion-IO 1.x "
    "(PCMS_FUSION_ENABLE_WRAPPED)");
}

} // namespace pcms::fusion
