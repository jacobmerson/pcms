#include "pcms/fusion/fusion.hpp"
#include <pcms/utility/assert.hpp>

namespace pcms::fusion
{

std::shared_ptr<Source> OpenNimrod(const std::string& /*dump*/,
                                   const std::string& /*fields*/,
                                   const std::string& /*case_dir*/)
{
  throw pcms::pcms_error(
    "pcms::fusion::OpenNimrod: Fusion-IO was built without NIMROD "
    "(PCMS_FUSION_ENABLE_NIMROD)");
}

} // namespace pcms::fusion
