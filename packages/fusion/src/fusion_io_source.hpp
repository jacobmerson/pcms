#ifndef PCMS_FUSION_SRC_FUSION_IO_SOURCE_HPP
#define PCMS_FUSION_SRC_FUSION_IO_SOURCE_HPP

// Private (not installed): the definition of the opaque FusionIOSource, for
// the Fusion-IO geometry and its tests.

#include "pcms/fusion/fusion.hpp"
#include <fusion_io.h>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace pcms::fusion::detail
{

/// Closes a Fusion-IO source. Unlike deleting it, fio_close_source also closes
/// the file, which some sources (M3D-C1) do not do in their destructor.
struct FusionIOClose
{
  void operator()(fio_source* source) const { fio_close_source(&source); }
};

using FusionIOSourcePtr = std::unique_ptr<fio_source, FusionIOClose>;
using FusionIOFieldPtr = std::unique_ptr<fio_field>;

/// Fusion-IO's field type for a quantity.
[[nodiscard]] field_type FieldTypeOf(Quantity quantity);

/// 3 for vector quantities, 1 for scalars.
[[nodiscard]] int NumComponents(Quantity quantity);

/// Whether Fusion-IO 1.x provides the derivatives of a quantity of a format
/// (the fields that override fio_field::eval_deriv): M3D-C1 scalars, vector
/// potential and magnetic field; the geqdsk poloidal flux.
[[nodiscard]] bool ProvidesDerivatives(Format format, Quantity quantity);

/// The "time" attribute of time slice `slice` (-1: the equilibrium) of the
/// M3D-C1 file at `path`, unscaled, read without loading the slice; nullopt
/// if the file has no such slice or time.
/// @throws FileError if the file cannot be opened
[[nodiscard]] std::optional<Real> ReadM3DC1SliceTime(const std::string& path,
                                                     int slice);

/// An open Fusion-IO source and the quantities it provides.
class FusionIOSource
{
public:
  /// @param format the format `source` reads
  /// @param source must have cylindrical geometry
  /// @param path the file `source` reads
  FusionIOSource(Format format, FusionIOSourcePtr source,
                 std::string path = {});

  [[nodiscard]] Format GetFormat() const noexcept { return format_; }

  /// Fusion-IO's interface is not const-correct, so this is shallow const.
  [[nodiscard]] fio_source& Get() const noexcept { return *source_; }

  /// Reads a quantity of the source; throws if Fusion-IO cannot.
  [[nodiscard]] FusionIOFieldPtr GetField(Quantity quantity,
                                          const fio_option_list& options) const;

  /// The quantities the source lists, in Quantity order.
  [[nodiscard]] const std::vector<Quantity>& Quantities() const noexcept
  {
    return quantities_;
  }

  [[nodiscard]] bool Provides(Quantity quantity) const;

  /// The time of a time slice (-1: the equilibrium), as 1.x's
  /// get_slice_time; nullopt if the source has none. M3D-C1 sources read
  /// it from the file's metadata, without loading the slice.
  [[nodiscard]] std::optional<Real> SliceTime(int slice) const;

  /// Throws, naming the quantities it provides, unless it provides
  /// `quantity`.
  void RequireProvided(Quantity quantity) const;

  /// A field of the source (a scalar if it has one) whose evaluation tells
  /// whether a point is inside the source's domain. Read on first use.
  [[nodiscard]] fio_field& DomainProbe() const;

  /// For M3D-C1 sources, the mesh DomainProbe() is evaluated on: a point is
  /// inside the domain if m3dc1_mesh::in_element finds it, the search the
  /// probe's evaluation starts with. Null for other formats and for
  /// stellarator meshes (whose fields map the coordinates first). Read on
  /// first use; the source owns it.
  [[nodiscard]] m3dc1_mesh* DomainMesh() const;

private:
  Format format_;
  FusionIOSourcePtr source_;
  std::string path_;
  std::vector<Quantity> quantities_;
  mutable FusionIOFieldPtr probe_;
  mutable std::optional<m3dc1_mesh*> domain_mesh_;
};

} // namespace pcms::fusion::detail

#endif // PCMS_FUSION_SRC_FUSION_IO_SOURCE_HPP
