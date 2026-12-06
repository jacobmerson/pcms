#ifndef PCMS_FUSION_FUSION_HPP
#define PCMS_FUSION_FUSION_HPP

/// pcms::fusion: fields of fusion simulation codes as PCMS functions.
///
/// A Source is an open file (or dump) of one code. Its quantities are created
/// as pcms::Function objects, which are evaluated, differentiated, mapped and
/// transferred with PCMS. They share the source's geometry, so points bound
/// once (pcms::QueryPoints on GetGeometry()) serve every quantity (GPEC
/// sources: a geometry per part, see Source::GetGeometry). Points are
/// (R, phi, Z) cylindrical coordinates
/// (pcms CylindricalRThetaZ: right-handed, phi is theta), and vector values
/// are physical cylindrical components. Value bases carry units: readers
/// return the source's native units, with no conversion. Meshes are serial
/// for now: every rank opens the whole source.

#include <pcms/field/field.hpp>
#include <pcms/field/field_metadata.hpp>
#include <pcms/field/value_view.hpp>
#include <pcms/geometry/geometry.hpp>
#include <pcms/utility/assert.hpp>
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace pcms::fusion
{

using Real = pcms::Real;

/// The source cannot do what was asked (e.g. a quantity this backend cannot
/// evaluate).
struct UnsupportedError : pcms_error
{
  using pcms_error::pcms_error;
};

/// An option or argument the source does not accept.
struct InvalidOptionError : pcms_error
{
  using pcms_error::pcms_error;
};

/// The file lacks data the field needs.
struct MissingDataError : pcms_error
{
  using pcms_error::pcms_error;
};

/// A file could not be opened or read.
struct FileError : pcms_error
{
  using pcms_error::pcms_error;
};

/// A point (R, phi, Z).
using Point = std::array<Real, 3>;

/// The box from `min` to `max` in (R, phi, Z).
struct Box
{
  Point min;
  Point max;
};

/// File formats read through Fusion-IO 1.x.
enum class Format
{
  M3DC1,
  GEQDSK,
  GATO,
  MARS,
  GPEC
};

/// Quantities a source can provide (Fusion-IO 1.x's field types).
enum class Quantity
{
  // scalars
  Alpha,
  ScalarPotential,
  TotalPressure,
  PoloidalFlux,
  PoloidalFluxNorm,
  TotalRadiation,
  Resistivity,
  Viscosity,
  ThermalDiffusivity,
  BootstrapCurrent,
  BootstrapCurrentDnDpsi,
  BootstrapCurrentDteDpsi,
  BootstrapCurrentDtiDpsi,
  BootstrapCurrentL31,
  BootstrapCurrentL32,
  BootstrapCurrentL34,
  BootstrapCurrentAlpha,
  // species-dependent scalars (see Options::species)
  Pressure,
  Density,
  Temperature,
  // vectors
  ElectricField,
  VectorPotential,
  MagneticField,
  CurrentDensity,
  FluidVelocity,
  // species-dependent vectors
  Velocity
};

/// Fusion-IO's name for a quantity, e.g. "magnetic field".
std::string_view Name(Quantity quantity);

/// Which part of a field to evaluate.
enum class Part
{
  Total,
  Perturbed,
  Equilibrium
};

enum class Species
{
  MainIon,
  Electron
};

/// Scalar time series a source may provide.
enum class Series
{
  MagneticAxisPsi,
  LcfsPsi,
  MagneticAxisR,
  MagneticAxisZ
};

/// Options for CreateFunction. Unset members keep the source's default;
/// setting one the source or quantity does not take throws
/// InvalidOptionError.
struct Options
{
  /// Index into Times(); -1 selects the equilibrium.
  std::optional<int> timeslice;
  std::optional<Part> part;
  /// For species-dependent quantities.
  std::optional<Species> species;
  /// Scale of the perturbation of linear runs.
  std::optional<Real> linear_scale;
  /// Toroidal phase shift in radians: the field at phi is the source's field
  /// at phi - phase.
  std::optional<Real> phase;
};

/// A quantity a source provides and its number of components.
struct QuantityInfo
{
  Quantity quantity;
  int num_components;
};

/// An open source. Functions created from it keep it open.
class Source
{
public:
  virtual ~Source() = default;

  /// The geometry of the source's functions: bind query points on it once
  /// and evaluate any of its functions there. GPEC sources interpolate the
  /// equilibrium and the perturbation on grids of their own, so their
  /// functions are on the geometry of their part (and, for a perturbation,
  /// of the vacuum or total perturbation): this is the default Part::Total's;
  /// bind on a function's own (function.GetSpace().GetGeometry()).
  [[nodiscard]] virtual std::shared_ptr<const pcms::Geometry> GetGeometry()
    const = 0;

  /// The quantities CreateFunction accepts.
  [[nodiscard]] virtual std::vector<QuantityInfo> Quantities() const = 0;

  /// Times of the time slices; empty if the source has none.
  [[nodiscard]] virtual std::vector<Real> Times() const = 0;

  /// The extent of the source's domain (1.x's get_bounding_box): the (R, Z)
  /// box of an M3D-C1 mesh's elements, phi over the toroidal period (the
  /// periodic axis of the geometry's phi);
  /// nullopt where 1.x has none (other formats, stellarator meshes and
  /// NIMROD).
  [[nodiscard]] virtual std::optional<Box> BoundingBox() const = 0;

  /// Value of a time series at `time`, or nullopt if the source has none.
  [[nodiscard]] virtual std::optional<Real> EvaluateSeries(Series series,
                                                           Real time) const = 0;

  /// The quantity as a function of (R, phi, Z) on GetGeometry() (GPEC: on
  /// its part's geometry); it holds no values in PCMS, so it can be
  /// evaluated and used as a transfer source but not written. Throws if the
  /// source does not provide the quantity or an option.
  ///
  /// The bases its evaluators write (PointEvaluator::OutputBasis):
  /// - Value: scalars, or vectors in physical cylindrical components
  ///   (ValueBasis::PhysicalVector);
  /// - Gradient, where the source provides derivatives (scalar quantities
  ///   only, so far): natural cylindrical components (d/dR, d/dphi, d/dZ),
  ///   as 1.x's eval_deriv (ValueBasis::NaturalCovector);
  /// - Hessian (Evaluation::Native scalars): physical cylindrical components,
  ///   rows and columns (R, phi, Z), rank-2 covariant.
  /// Other components are obtained through the evaluator, e.g.
  /// `evaluator->EvaluateInBasis(f, pcms::ValueBasis::PhysicalCovector(
  /// source->GetGeometry()->GetCoordinateSystem()))` for a physical gradient.
  [[nodiscard]] virtual pcms::Function<Real> CreateFunction(
    Quantity quantity, const Options& options = {}) const = 0;
};

/// A term of CreateSum: `weight` times the quantity of `source` with
/// `options`.
struct SumTerm
{
  std::shared_ptr<const Source> source;
  Options options;
  Real weight = 1;
};

/// The weighted sum of `quantity` over `terms` as one function on their
/// source's geometry, e.g. an equilibrium and a scaled perturbation. Native
/// sources sum the stored coefficients; Fusion-IO 1.x sources sum the values
/// point by point. One term of weight 1 is its CreateFunction.
/// @throws if `terms` is empty, the terms are of different sources (sources on
///         different spaces must be transferred onto a shared space first),
///         or the source cannot sum the quantity (NIMROD sources)
[[nodiscard]] pcms::Function<Real> CreateSum(Quantity quantity,
                                             const std::vector<SumTerm>& terms);

/// How the functions of a source opened with Open are evaluated.
enum class Evaluation
{
  /// by Fusion-IO 1.x, point by point on the host (every format)
  FusionIO,
  /// by Kokkos kernels on the device, from the file's mesh and coefficients
  /// as Fusion-IO 1.x reads them: M3D-C1 sources with a 2D mesh, whose
  /// fields are axisymmetric or of one toroidal mode (linear runs). The
  /// scalar quantities (with gradients and Hessians) and the vector
  /// quantities (values) of 1.x's M3D-C1 reader are evaluated at
  /// (R, phi, Z) points, as with FusionIO, in the same bases (see
  /// Source::CreateFunction: gradients in natural, Hessians in physical
  /// cylindrical components). The fluid velocity and vector potential
  /// differ from 1.x's where 1.x appears wrong (see the package's README).
  /// Quantities() lists those whose stored fields the file has.
  /// CreateFunction throws for the quantities and options it does not
  /// evaluate natively; open the source with FusionIO for those.
  Native
};

/// Opens a file through Fusion-IO 1.x, e.g. an M3D-C1 C1.h5 (with its
/// time-slice files next to it) or a geqdsk file. Only sources with
/// cylindrical geometry are supported.
/// @param evaluation how the source's functions are evaluated; by default
///        Native for M3D-C1 sources that can be evaluated natively (a 2D
///        mesh, and PCMS_FUSION_ENABLE_NATIVE), FusionIO otherwise
/// @throws if `evaluation` is Native and the source cannot be evaluated
///         natively, or Fusion-IO was built without native evaluation
///         (PCMS_FUSION_ENABLE_NATIVE)
std::shared_ptr<Source> Open(
  Format format, const std::string& path,
  std::optional<Evaluation> evaluation = std::nullopt);

/// Opens a NIMROD dump for the fields named by NIMROD's single-character ids
/// in `fields` (e.g. "bvn"). NIMROD's evaluator holds one dump per process,
/// so this throws while another NIMROD source is open. Only toroidal cases
/// are supported, and only the Part option. Not thread safe.
///
/// @param case_dir directory holding the case's nimrod.in (default: the
/// current directory); it must be writable. `dump` is relative to the
/// current directory.
/// @throws if Fusion-IO was built without NIMROD
std::shared_ptr<Source> OpenNimrod(const std::string& dump,
                                   const std::string& fields,
                                   const std::string& case_dir = "");

} // namespace pcms::fusion

#endif // PCMS_FUSION_FUSION_HPP
