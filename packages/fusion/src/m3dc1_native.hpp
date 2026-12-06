#ifndef PCMS_FUSION_SRC_M3DC1_NATIVE_HPP
#define PCMS_FUSION_SRC_M3DC1_NATIVE_HPP

// Private (not installed): M3D-C1 fields evaluated natively, by Kokkos
// kernels on PCMS's Omega_h geometry, instead of by Fusion-IO 1.x. Fusion-IO
// 1.x still reads the file (mesh and coefficients); the evaluation reproduces
// m3dc1_field::eval.

#include "pcms/fusion/fusion.hpp"
#include "pcms/geometry/geometry.hpp"
#include "pcms/localization/candidate_map.hpp"
#include "pcms/localization/shapes.hpp"
#include "pcms/utility/memory_spaces.hpp"
#include <Kokkos_Core.hpp>
#include <Omega_h_library.hpp>
#include <Omega_h_mesh.hpp>
#include <memory>
#include <optional>
#include <vector>

class m3dc1_mesh;

namespace pcms::fusion::detail
{

class FusionIOSource;

/// How native M3D-C1 binds locate the points' (R, Z) in the elements.
enum class NativeSearch
{
  /// containment in the elements' triangles, built from their frames, among
  /// the candidates of a pcms::CandidateMap
  CandidateMap,
  /// the search of the Omega_h geometry of the merged mesh
  OmegaH
};

/// The search of new native M3D-C1 binds: OmegaH if the environment variable
/// PCMS_FUSION_NATIVE_SEARCH is "omega_h", else CandidateMap.
[[nodiscard]] NativeSearch SelectedNativeSearch();

/// The (R, Z) mesh of an M3D-C1 file as an Omega_h triangle mesh, its PCMS
/// geometry (CylindricalRZ) and the element frames.
///
/// M3D-C1 stores each triangle as a frame: the origin (x, z), the rotation
/// (co, sn) of its local (xi, eta) axes and the extents a, b, c of its
/// vertices (-b, 0), (a, 0), (0, c) in them (m3dc1_mesh::local_to_global).
/// The mesh's vertices are those corners, merged within 1e-4 of the smallest
/// element's a + b + c (the frames are stored in single precision; 1.x's
/// m3dc1_mesh::shared_nodes uses the element's own bound); its elements are
/// the file's, in the file's order, so an element id of the geometry's search
/// is the file's element. Evaluation uses the frames, as 1.x does.
class M3DC1NativeMesh final
  : public std::enable_shared_from_this<M3DC1NativeMesh>
{
public:
  /// [element][x, z, co, sn, b]: what global_to_local needs
  using Frames = Kokkos::View<const pcms::Real**, Kokkos::LayoutRight,
                              pcms::DeviceMemorySpace>;

  /// Own it by std::shared_ptr (GetGeometry uses shared_from_this()).
  /// @param mesh a 2D (not stellarator) M3D-C1 mesh
  explicit M3DC1NativeMesh(const m3dc1_mesh& mesh);
  M3DC1NativeMesh(const M3DC1NativeMesh&) = delete;
  M3DC1NativeMesh& operator=(const M3DC1NativeMesh&) = delete;

  /// The geometry of the mesh, which keeps this object (and so the mesh it
  /// refers to) alive.
  [[nodiscard]] std::shared_ptr<const pcms::Geometry> GetGeometry() const;

  [[nodiscard]] const Frames& GetFrames() const noexcept { return frames_; }

  /// The Omega_h mesh of the geometry.
  [[nodiscard]] Omega_h::Mesh& GetMesh() const noexcept { return *mesh_; }

  [[nodiscard]] pcms::LO NumElements() const noexcept
  {
    return static_cast<pcms::LO>(frames_.extent(0));
  }

  /// The toroidal period of the file's mesh (m3dc1_mesh::period).
  [[nodiscard]] pcms::Real ToroidalPeriod() const noexcept { return period_; }

  /// The elements as triangles: the corners of their frames, not merged.
  [[nodiscard]] const Kokkos::View<const pcms::Simplex<2>*>& GetTriangles()
    const noexcept
  {
    return triangles_;
  }

  /// The triangles binned on a uniform grid over their bounding box.
  [[nodiscard]] const pcms::CandidateMap<2>& GetCandidateMap() const noexcept
  {
    return candidates_;
  }

  /// Distance from an element's edges within which a point is in it: 1e-4 of
  /// the smallest element's a + b + c (as the merge tolerance and 1.x's
  /// m3dc1_mesh::is_in_element_local; it covers the gaps between neighbours
  /// whose single-precision frames do not quite meet), or the environment
  /// variable PCMS_FUSION_NATIVE_SEARCH_TOLERANCE.
  [[nodiscard]] pcms::Real SearchTolerance() const noexcept
  {
    return tolerance_;
  }

private:
  // declared in destruction order: the geometry refers to the mesh, and the
  // mesh to the library
  std::unique_ptr<Omega_h::Library> library_;
  std::unique_ptr<Omega_h::Mesh> mesh_;
  std::shared_ptr<const pcms::Geometry> geometry_;
  Frames frames_;
  pcms::Real period_;
  pcms::Real tolerance_;
  Kokkos::View<const pcms::Simplex<2>*> triangles_;
  pcms::CandidateMap<2> candidates_;
};

/// An M3D-C1 source whose functions are evaluated natively. GetGeometry()
/// takes (R, phi, Z) points (CylindricalRThetaZ, as the Fusion-IO 1.x
/// source's) and locates their (R, Z) projection on the M3DC1NativeMesh's
/// geometry. CreateFunction creates the fields of `source` on its 2D mesh,
/// axisymmetric or of one toroidal mode (linear runs): the scalar quantities
/// Fusion-IO 1.x reads as one stored field (poloidal flux and its normalized
/// form, pressures but the main ion's, densities, temperatures, resistivity,
/// radiation, bootstrap-current terms), with Gradient and Hessian, and the
/// magnetic field, as physical cylindrical components. Quantities, times
/// and series are `wrapped`'s.
/// @param source an M3D-C1 source
/// @param wrapped the Fusion-IO 1.x source of `source`
/// @throws pcms_error if the file's mesh is not a 2D M3D-C1 mesh
std::shared_ptr<Source> CreateM3DC1NativeSource(
  std::shared_ptr<FusionIOSource> source, std::shared_ptr<Source> wrapped);

/// pcms::fusion::CreateSum of the terms of a source from
/// CreateM3DC1NativeSource; nullopt for other sources.
[[nodiscard]] std::optional<pcms::Function<pcms::Real>> CreateM3DC1NativeSum(
  Quantity quantity, const std::vector<SumTerm>& terms);

} // namespace pcms::fusion::detail

#endif // PCMS_FUSION_SRC_M3DC1_NATIVE_HPP
