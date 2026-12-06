#include "fusion_io_space.hpp"
#include "fusion_io_source.hpp"
#include "host_evaluation.hpp"
#include "quantity.hpp"
#include <hdf5.h>
#ifdef PCMS_FUSION_ENABLE_NATIVE
#include "m3dc1_native.hpp"
#endif
#include <algorithm>
#include <compare>
#include <cstdio>
#include <map>
#include <numbers>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace pcms::fusion::detail
{

// Private implementation built on PCMS's public types.
using namespace pcms;

namespace
{

struct QuantityEntry
{
  Quantity quantity;
  field_type type;
};

// Fusion-IO 1.x's field types.
constexpr QuantityEntry QuantityTable[] = {
  {Quantity::Alpha, FIO_ALPHA},
  {Quantity::ScalarPotential, FIO_SCALAR_POTENTIAL},
  {Quantity::TotalPressure, FIO_TOTAL_PRESSURE},
  {Quantity::PoloidalFlux, FIO_POLOIDAL_FLUX},
  {Quantity::PoloidalFluxNorm, FIO_POLOIDAL_FLUX_NORM},
  {Quantity::TotalRadiation, FIO_TOTAL_RADIATION},
  {Quantity::Resistivity, FIO_RESISTIVITY},
  {Quantity::Viscosity, FIO_VISCOSITY},
  {Quantity::ThermalDiffusivity, FIO_THERMAL_DIFFUSIVITY},
  {Quantity::BootstrapCurrent, FIO_JBS},
  {Quantity::BootstrapCurrentDnDpsi, FIO_JBS_dndpsi},
  {Quantity::BootstrapCurrentDteDpsi, FIO_JBS_dtedpsi},
  {Quantity::BootstrapCurrentDtiDpsi, FIO_JBS_dtidpsi},
  {Quantity::BootstrapCurrentL31, FIO_JBS_L31},
  {Quantity::BootstrapCurrentL32, FIO_JBS_L32},
  {Quantity::BootstrapCurrentL34, FIO_JBS_L34},
  {Quantity::BootstrapCurrentAlpha, FIO_JBS_alpha},
  {Quantity::Pressure, FIO_PRESSURE},
  {Quantity::Density, FIO_DENSITY},
  {Quantity::Temperature, FIO_TEMPERATURE},
  {Quantity::ElectricField, FIO_ELECTRIC_FIELD},
  {Quantity::VectorPotential, FIO_VECTOR_POTENTIAL},
  {Quantity::MagneticField, FIO_MAGNETIC_FIELD},
  {Quantity::CurrentDensity, FIO_CURRENT_DENSITY},
  {Quantity::FluidVelocity, FIO_FLUID_VELOCITY},
  {Quantity::Velocity, FIO_VELOCITY},
};

int FusionIOPart(Part part)
{
  switch (part) {
    case Part::Total: return FIO_TOTAL;
    case Part::Perturbed: return FIO_PERTURBED_ONLY;
    case Part::Equilibrium: return FIO_EQUILIBRIUM_ONLY;
  }
  throw InvalidOptionError("pcms::fusion: unknown part");
}

int FusionIOSpecies(Species species)
{
  switch (species) {
    case Species::MainIon: return FIO_MAIN_ION;
    case Species::Electron: return FIO_ELECTRON;
  }
  throw InvalidOptionError("pcms::fusion: unknown species");
}

series_type FusionIOSeries(Series series)
{
  switch (series) {
    case Series::MagneticAxisPsi: return FIO_MAGAXIS_PSI;
    case Series::LcfsPsi: return FIO_LCFS_PSI;
    case Series::MagneticAxisR: return FIO_MAGAXIS_R;
    case Series::MagneticAxisZ: return FIO_MAGAXIS_Z;
  }
  throw InvalidOptionError("pcms::fusion: unknown series");
}

std::string_view FormatName(Format format)
{
  switch (format) {
    case Format::M3DC1: return "M3D-C1";
    case Format::GEQDSK: return "geqdsk";
    case Format::GATO: return "GATO";
    case Format::MARS: return "MARS";
    case Format::GPEC: return "GPEC";
  }
  return "unknown";
}

const QuantityEntry& EntryOf(Quantity quantity)
{
  for (const auto& entry : QuantityTable) {
    if (entry.quantity == quantity) {
      return entry;
    }
  }
  throw InvalidOptionError("pcms::fusion: unknown quantity");
}

// An HDF5 identifier, closed with `close` (H5Fclose, H5Gclose, ...) unless
// negative.
class H5Id
{
public:
  H5Id(hid_t id, herr_t (*close)(hid_t)) noexcept : id_(id), close_(close) {}
  H5Id(const H5Id&) = delete;
  H5Id& operator=(const H5Id&) = delete;
  ~H5Id()
  {
    if (id_ >= 0) {
      close_(id_);
    }
  }

  [[nodiscard]] hid_t Get() const noexcept { return id_; }

private:
  hid_t id_;
  herr_t (*close_)(hid_t);
};

// A field of a source read with its options, and its weight in a sum.
struct FusionIOTerm
{
  FusionIOFieldPtr field;
  Real weight = 1;
};

// A quantity of a source: the weighted sum of its terms' fields.
struct FusionIOQuantity
{
  std::shared_ptr<FusionIOSource> source;
  std::vector<FusionIOTerm> terms;
};

// A quantity of a Fusion-IO source as field data; PCMS holds no values.
class FusionIOQuantityData final : public FieldData<Real>
{
public:
  FusionIOQuantityData(FusionIOQuantity quantity, ValueBasis basis)
    : quantity(std::move(quantity)), basis_(std::move(basis))
  {
  }

  [[nodiscard]] FieldValueType GetValueType() const override
  {
    return ValueTypeOf(basis_);
  }

  [[nodiscard]] const ValueBasis& GetValueBasis() const override
  {
    return basis_;
  }

  FusionIOQuantity quantity;

private:
  ValueBasis basis_;
};

// The query points of a Fusion-IO geometry located in its domain, with each
// point's Fusion-IO search hint (sizeof_search_hint() bytes per point; for
// M3D-C1 the element to try first). Every evaluator created from the binding
// shares it.
//
// The hints are state of the binding, sized to its capacity, and survive a
// Geometry::Rebind, so that points that move start their search where they
// were (the warm start lockstep tracers need); points beyond the previous
// capacity start from zero, a valid first guess. Fusion-IO's evaluation
// writes back the hint it used, hence the mutable hints. For M3D-C1 sources,
// whose points are located at bind, that write-back stores the element the
// bind found for every field on the probe's mesh, so evaluations do not
// change the binding observably; other formats have no hints.
//
// Not thread safe: neither is Fusion-IO 1.x.
class FusionIOBinding final : public HostBoundPoints
{
public:
  FusionIOBinding(std::shared_ptr<const Geometry> geometry,
                  const BindRequest& request,
                  std::shared_ptr<FusionIOSource> source, fio_field* probe)
    : HostBoundPoints(std::move(geometry), request),
      source_(std::move(source)),
      probe_(probe),
      hint_size_(static_cast<size_t>(source_->Get().sizeof_search_hint())),
      hints_(hint_size_ * static_cast<size_t>(NumPoints()), 0)
  {
    Locate();
  }

  /// The Fusion-IO search hint of query point i; null if the source has none.
  [[nodiscard]] fio_hint Hint(size_t i) const
  {
    return hint_size_ > 0 ? &hints_[i * hint_size_] : nullptr;
  }

  /// Whether the points were located in the domain; otherwise (under ERROR,
  /// without a mesh to search) evaluation finds the points outside.
  [[nodiscard]] bool Located() const noexcept { return located_; }

protected:
  void RebindImpl() override
  {
    RefreshHostViews();
    const size_t size = hint_size_ * static_cast<size_t>(NumPoints());
    if (hints_.size() < size) {
      hints_.resize(size, 0);
    }
    Locate();
  }

private:
  // Locates the points: M3D-C1 sources search the domain probe's mesh, which
  // finds the points and elements the probe's evaluation would without
  // evaluating it, and leaves each point's element in its hint; otherwise
  // the probe is evaluated under FILL. The result holds for every quantity
  // on the geometry's domain.
  void Locate()
  {
    const auto n = static_cast<size_t>(NumPoints());
    located_ = true;
    m3dc1_mesh* mesh = probe_ == nullptr ? source_->DomainMesh() : nullptr;
    if (mesh != nullptr) {
      // The probe's phase is 0, so its phi is the point's.
      Kokkos::View<bool*, HostMemorySpace> inside(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "fusionio_inside"), n);
      for (size_t i = 0; i < n; ++i) {
        int* element = static_cast<int*>(Hint(i));
        *element = mesh->in_element(points(i, 0), points(i, 1), points(i, 2),
                                    nullptr, nullptr, nullptr, *element);
        inside(i) = *element >= 0;
      }
      SetFound(inside);
      return;
    }
    if (Policy().mode != OutOfBoundsMode::FILL) {
      located_ = false;
      return;
    }
    fio_field& probe = probe_ != nullptr ? *probe_ : source_->DomainProbe();
    std::vector<Real> values(static_cast<size_t>(probe.dimension()));
    Kokkos::View<bool*, HostMemorySpace> inside(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "fusionio_inside"), n);
    for (size_t i = 0; i < n; ++i) {
      const int status = probe.eval(&points(i, 0), values.data(), Hint(i));
      inside(i) = status != FIO_OUT_OF_BOUNDS;
      if (status != FIO_SUCCESS && status != FIO_OUT_OF_BOUNDS) {
        throw pcms_error("FusionIOGeometry: locating query point " +
                         std::to_string(i) + " failed (Fusion-IO error " +
                         std::to_string(status) + ")");
      }
    }
    SetFound(inside);
  }

  std::shared_ptr<FusionIOSource> source_;
  // the geometry's domain probe; null for the source's
  fio_field* probe_;
  bool located_ = false;
  size_t hint_size_;
  // hint_size_ bytes per point, for the binding's capacity
  mutable std::vector<char> hints_;
};

// Evaluates a quantity, or its gradient, which Fusion-IO provides for scalar
// quantities of some formats. Fusion-IO evaluation is not thread safe, don't
// call Evaluate concurrently.
class FusionIOEvaluator final : public PointEvaluator<Real>
{
public:
  FusionIOEvaluator(std::shared_ptr<const FusionIOBinding> bound,
                    DifferentialOperator op,
                    std::shared_ptr<const FieldLayout> layout)
    : PointEvaluator<Real>(bound, op, std::move(layout)),
      bound_(std::move(bound))
  {
  }

protected:
  void EvaluateImpl(const Field<Real>& field,
                    ValueView<Real, DeviceMemorySpace> values) const override
  {
    const auto* data =
      dynamic_cast<const FusionIOQuantityData*>(&field.GetData());
    if (data == nullptr) {
      throw pcms_error(
        "FusionIOGeometry: the field is not a quantity of a Fusion-IO source");
    }
    const auto out = values.GetValues();
    const auto& points = bound_->points;
    const auto host_out = HostRowsLike(out);
    const auto& terms = data->quantity.terms;
    const bool gradient = Operator() == DifferentialOperator::Gradient;
    const size_t columns = host_out.extent(1);
    std::vector<Real> term_values(columns);
    for (size_t k = 0; k < bound_->found.extent(0); ++k) {
      const auto i = static_cast<size_t>(bound_->found(k));
      Real* row = &host_out(i, 0);
      for (size_t t = 0; t < terms.size(); ++t) {
        fio_field& field = *terms[t].field;
        Real* values = t == 0 ? row : term_values.data();
        // some fields add to the values (gpec_magnetic_field's perturbation)
        std::fill(values, values + columns, Real{0});
        const int status =
          gradient ? field.eval_deriv(&points(i, 0), values, bound_->Hint(i))
                   : field.eval(&points(i, 0), values, bound_->Hint(i));
        Check(status, i);
        const Real weight = terms[t].weight;
        for (size_t c = 0; c < columns; ++c) {
          if (t > 0) {
            row[c] += weight * values[c];
          } else if (weight != 1) {
            row[c] *= weight;
          }
        }
      }
    }
    CopyToOutput(host_out, out);
  }

private:
  // Throws for a Fusion-IO status other than FIO_SUCCESS at query point i.
  void Check(int status, size_t i) const
  {
    if (status == FIO_OUT_OF_BOUNDS) {
      throw pcms_error(
        "FusionIOGeometry: query point " + std::to_string(i) +
        (bound_->Located()
           ? " is outside this quantity's domain, but its geometry's domain "
             "probe found it: the probe's and the quantity's domains differ"
           : " is outside the source's domain"));
    }
    if (status != FIO_SUCCESS) {
      throw pcms_error("FusionIOGeometry: evaluation failed at query "
                       "point " +
                       std::to_string(i) + " (Fusion-IO error " +
                       std::to_string(status) + ")");
    }
  }

  std::shared_ptr<const FusionIOBinding> bound_;
};

} // namespace

field_type FieldTypeOf(Quantity quantity)
{
  return EntryOf(quantity).type;
}

int NumComponents(Quantity quantity)
{
  // Fusion-IO's vector field types start at FIO_ELECTRIC_FIELD (1001).
  return FieldTypeOf(quantity) >= FIO_ELECTRIC_FIELD ? 3 : 1;
}

bool ProvidesDerivatives(Format format, Quantity quantity)
{
  switch (format) {
    case Format::M3DC1:
      return NumComponents(quantity) == 1 ||
             quantity == Quantity::VectorPotential ||
             quantity == Quantity::MagneticField;
    case Format::GEQDSK: return quantity == Quantity::PoloidalFlux;
    case Format::GATO:
    case Format::MARS:
    case Format::GPEC: return false;
  }
  return false;
}

std::optional<Real> ReadM3DC1SliceTime(const std::string& path, int slice)
{
  const H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  if (file.Get() < 0) {
    throw FileError("pcms::fusion: could not open " + path);
  }
  // m3dc1_file::time_name
  char name[32];
  if (slice < 0) {
    std::snprintf(name, sizeof(name), "equilibrium");
  } else {
    std::snprintf(name, sizeof(name), "time_%03d", slice);
  }
  if (H5Lexists(file.Get(), name, H5P_DEFAULT) <= 0) {
    return std::nullopt;
  }
  // an external link's file may be missing
  hid_t group_id = -1;
  H5E_BEGIN_TRY
  {
    group_id = H5Gopen2(file.Get(), name, H5P_DEFAULT);
  }
  H5E_END_TRY;
  const H5Id group(group_id, H5Gclose);
  if (group.Get() < 0 || H5Aexists(group.Get(), "time") <= 0) {
    return std::nullopt;
  }
  const H5Id attribute(H5Aopen(group.Get(), "time", H5P_DEFAULT), H5Aclose);
  Real time = 0.;
  if (attribute.Get() < 0 ||
      H5Aread(attribute.Get(), H5T_NATIVE_DOUBLE, &time) < 0) {
    return std::nullopt;
  }
  return time;
}

FusionIOSource::FusionIOSource(Format format, FusionIOSourcePtr source,
                               std::string path)
  : format_(format), source_(std::move(source)), path_(std::move(path))
{
  // Points are passed to Fusion-IO as (R, phi, Z), which only holds for
  // cylindrical sources.
  int geometry = -1;
  if (source_->get_int_parameter(FIO_GEOMETRY, &geometry) != FIO_SUCCESS ||
      geometry != FIO_CYLINDRICAL) {
    throw UnsupportedError(
      "pcms::fusion::Open: only sources with cylindrical geometry are "
      "supported");
  }
  fio_source::fio_field_list fields;
  source_->get_available_fields(&fields);
  for (const auto& entry : QuantityTable) {
    if (std::ranges::find(fields, entry.type) != fields.end()) {
      quantities_.push_back(entry.quantity);
    }
  }
}

bool FusionIOSource::Provides(Quantity quantity) const
{
  return std::ranges::find(quantities_, quantity) != quantities_.end();
}

std::optional<Real> FusionIOSource::SliceTime(int slice) const
{
  if (const auto* m3dc1 = dynamic_cast<const m3dc1_source*>(source_.get());
      m3dc1 != nullptr && !path_.empty()) {
    // m3dc1_source::get_slice_time's scaling
    const auto time = ReadM3DC1SliceTime(path_, slice);
    return time ? std::optional<Real>(*time * m3dc1->t0) : std::nullopt;
  }
  Real time = 0.;
  if (source_->get_slice_time(slice, &time) != FIO_SUCCESS) {
    return std::nullopt;
  }
  return time;
}

void FusionIOSource::RequireProvided(Quantity quantity) const
{
  if (!Provides(quantity)) {
    std::vector<std::string> available;
    for (const Quantity known : quantities_) {
      available.emplace_back(Name(known));
    }
    ThrowUnknownQuantity("pcms::fusion", Name(quantity), available);
  }
}

FusionIOFieldPtr FusionIOSource::GetField(Quantity quantity,
                                          const fio_option_list& options) const
{
  fio_field* field = nullptr;
  const int status =
    source_->get_field(FieldTypeOf(quantity), &field, &options);
  FusionIOFieldPtr owned(field);
  if (status != FIO_SUCCESS) {
    const std::string message =
      "pcms::fusion: could not read \"" + std::string(Name(quantity)) +
      "\" (Fusion-IO error " + std::to_string(status) + ")";
    if (status == FIO_UNSUPPORTED) {
      throw UnsupportedError(message);
    }
    if (status == FIO_FILE_ERROR) {
      throw FileError(message);
    }
    throw MissingDataError(message);
  }
  return owned;
}

fio_field& FusionIOSource::DomainProbe() const
{
  if (probe_ != nullptr) {
    return *probe_;
  }
  // Sources list quantities their file may lack, so try the ones every MHD
  // source has first (the poloidal flux is a cheap scalar), then the rest.
  std::vector<Quantity> candidates = {Quantity::PoloidalFlux,
                                      Quantity::MagneticField};
  candidates.insert(candidates.end(), quantities_.begin(), quantities_.end());
  // The equilibrium part is the cheapest to evaluate, and for M3D-C1 it is
  // on the mesh already loaded rather than a time slice's.
  fio_option_list options;
  source_->get_field_options(&options);
  options.set_option(FIO_PART, FIO_EQUILIBRIUM_ONLY);
  for (const Quantity quantity : candidates) {
    if (!Provides(quantity)) {
      continue;
    }
    fio_field* field = nullptr;
    if (source_->get_field(FieldTypeOf(quantity), &field, &options) ==
        FIO_SUCCESS) {
      probe_.reset(field);
      return *probe_;
    }
    delete field;
  }
  throw pcms_error(
    "pcms::fusion: none of the source's quantities can be read to "
    "locate points");
}

m3dc1_mesh* FusionIOSource::DomainMesh() const
{
  if (domain_mesh_) {
    return *domain_mesh_;
  }
  domain_mesh_ = nullptr;
  auto* m3dc1 = dynamic_cast<m3dc1_source*>(source_.get());
  if (m3dc1 == nullptr) {
    return nullptr;
  }
  // DomainProbe() of an M3D-C1 source is the equilibrium part of the
  // poloidal flux, which m3dc1_scalar_field::load reads from time slice -1,
  // or from the default slice if the file does not subtract the
  // equilibrium.
  fio_option_list options;
  source_->get_field_options(&options);
  int timeslice = 0;
  options.get_option(FIO_TIMESLICE, &timeslice);
  if (m3dc1->eqsubtract == 1) {
    timeslice = -1;
  }
  m3dc1_field* psi = m3dc1->file.load_field("psi", timeslice);
  if (psi != nullptr && dynamic_cast<m3dc1_stell_field*>(psi) == nullptr) {
    domain_mesh_ = psi->mesh;
  }
  return *domain_mesh_;
}

std::shared_ptr<FusionIOSource> OpenFusionIOSource(Format format,
                                                   const std::string& filename)
{
  int type = 0;
  switch (format) {
    case Format::M3DC1: type = FIO_M3DC1_SOURCE; break;
    case Format::GEQDSK: type = FIO_GEQDSK_SOURCE; break;
    case Format::GATO: type = FIO_GATO_SOURCE; break;
    case Format::MARS: type = FIO_MARS_SOURCE; break;
    case Format::GPEC: type = FIO_GPEC_SOURCE; break;
  }
  fio_source* opened = nullptr;
  const int status = fio_open_source(&opened, type, filename.c_str());
  // On failure fio_open_source has already deleted the source.
  if (status != FIO_SUCCESS) {
    throw FileError("pcms::fusion::Open: could not open '" + filename +
                    "' (Fusion-IO error " + std::to_string(status) + ")");
  }
  return std::make_shared<FusionIOSource>(format, FusionIOSourcePtr(opened),
                                          filename);
}

FusionIOGeometry::FusionIOGeometry(std::shared_ptr<FusionIOSource> source,
                                   std::shared_ptr<fio_field> probe)
  : source_(std::move(source)), probe_(std::move(probe))
{
  if (source_ == nullptr) {
    throw pcms_error("FusionIOGeometry: source must not be null");
  }
  Real period = 2 * std::numbers::pi;
  source_->Get().get_real_parameter(FIO_PERIOD, &period);
  system_ = csys::CreateCylindricalRThetaZ(period);
}

std::shared_ptr<BoundPoints> FusionIOGeometry::BindImpl(
  const BindRequest& request) const
{
  return std::make_shared<FusionIOBinding>(shared_from_this(), request, source_,
                                           probe_.get());
}

// The quantities of one representation of a Fusion-IO source: Value, and
// Gradient where Fusion-IO provides derivatives.
class FusionIOSpace final : public FunctionSpace
{
public:
  FusionIOSpace(std::shared_ptr<const FusionIOGeometry> geometry,
                int num_components, bool derivatives)
    : FunctionSpace(
        CreateEmptyLayout(geometry->GetCoordinateSystem(), num_components),
        nullptr, geometry),
      derivatives_(derivatives)
  {
  }

  [[nodiscard]] bool Supports(DifferentialOperator op) const noexcept override
  {
    return op == DifferentialOperator::Value ||
           (derivatives_ && op == DifferentialOperator::Gradient);
  }

protected:
  [[nodiscard]] FieldDataVariant CreateFieldData(
    Type /*storage_type*/, ValueBasis /*basis*/) const override
  {
    throw pcms_error("FusionIOSpace: a value type does not name a quantity; "
                     "use Source::CreateFunction(quantity)");
  }

  void ValidateFieldData(const FieldDataVariant& data) const override
  {
    if (dynamic_cast<const FusionIOQuantityData*>(RealFieldData(data)) ==
        nullptr) {
      throw pcms_error(
        "FusionIOSpace: the field data is not a Fusion-IO quantity");
    }
    FunctionSpace::ValidateFieldData(data);
  }

private:
  PointEvaluatorVariant CreatePointEvaluatorImpl(
    Type value_type, std::shared_ptr<const BoundPoints> bound,
    DifferentialOperator op) const override
  {
    if (value_type != Type::Real) {
      throw pcms_error("FusionIOSpace: only Real fields are evaluated");
    }
    auto binding = std::dynamic_pointer_cast<const FusionIOBinding>(bound);
    if (binding == nullptr) {
      throw pcms_error(
        "FusionIOSpace: the points were not bound on a Fusion-IO geometry");
    }
    CheckGradientComponents("FusionIOSpace", op,
                            GetLayout()->GetNumComponents());
    return std::unique_ptr<PointEvaluator<Real>>(
      std::make_unique<FusionIOEvaluator>(std::move(binding), op, GetLayout()));
  }

  bool derivatives_;
};

std::shared_ptr<const FunctionSpace> CreateFusionIOSpace(
  std::shared_ptr<const FusionIOGeometry> geometry, int num_components,
  bool derivatives)
{
  return std::make_shared<FusionIOSpace>(std::move(geometry), num_components,
                                         derivatives);
}

namespace
{

/// A Fusion-IO 1.x source as a pcms::fusion::Source: a geometry per domain
/// and a space per domain and representation of its quantities, created on
/// first use.
class FusionIOFileSource final : public Source
{
public:
  explicit FusionIOFileSource(std::shared_ptr<FusionIOSource> source)
    : source_(std::move(source))
  {
  }

  /// The geometry of the functions created without options.
  [[nodiscard]] std::shared_ptr<const Geometry> GetGeometry() const override
  {
    return DomainGeometry(DomainOf({SumTerm{}}));
  }

  [[nodiscard]] std::vector<QuantityInfo> Quantities() const override
  {
    std::vector<QuantityInfo> quantities;
    for (const Quantity quantity : source_->Quantities()) {
      quantities.push_back({quantity, NumComponents(quantity)});
    }
    return quantities;
  }

  [[nodiscard]] std::vector<Real> Times() const override
  {
    int num_timeslices = 0;
    if (source_->Get().get_int_parameter(FIO_NUM_TIMESLICES, &num_timeslices) !=
        FIO_SUCCESS) {
      return {};
    }
    std::vector<Real> times(num_timeslices);
    for (int i = 0; i < num_timeslices; ++i) {
      const auto time = source_->SliceTime(i);
      times[i] = time.value_or(0.);
      if (!time) {
        throw MissingDataError(
          "pcms::fusion: could not read the time of time slice " +
          std::to_string(i));
      }
    }
    return times;
  }

  [[nodiscard]] std::optional<Box> BoundingBox() const override
  {
    const m3dc1_mesh* mesh = source_->DomainMesh();
    Box box{};
    if (mesh == nullptr ||
        !mesh->extent(&box.min[0], &box.max[0], &box.min[1], &box.max[1],
                      &box.min[2], &box.max[2])) {
      return std::nullopt;
    }
    return box;
  }

  [[nodiscard]] std::optional<Real> EvaluateSeries(Series series,
                                                   Real time) const override
  {
    fio_series* opened = nullptr;
    if (source_->Get().get_series(FusionIOSeries(series), &opened) !=
          FIO_SUCCESS ||
        opened == nullptr) {
      return std::nullopt;
    }
    const std::unique_ptr<fio_series> owned(opened);
    Real value = 0;
    if (owned->eval(time, &value) != FIO_SUCCESS) {
      throw pcms_error(
        "pcms::fusion: could not evaluate a time series at t = " +
        std::to_string(time));
    }
    return value;
  }

  [[nodiscard]] Function<Real> CreateFunction(
    Quantity quantity, const Options& options) const override
  {
    return CreateSum(quantity, {SumTerm{nullptr, options}});
  }

  /// The weighted sum of the terms' fields; their sources are ignored.
  [[nodiscard]] Function<Real> CreateSum(
    Quantity quantity, const std::vector<SumTerm>& terms) const
  {
    std::vector<FusionIOTerm> fields;
    for (const auto& term : terms) {
      fields.push_back({Field(quantity, term.options), term.weight});
    }
    const Domain domain = DomainOf(terms);
    const int num_components = NumComponents(quantity);
    return Space(domain, num_components,
                 ProvidesDerivatives(source_->GetFormat(), quantity))
      ->CreateFunction<Real>(
        Metadata(quantity),
        std::make_unique<FusionIOQuantityData>(
          FusionIOQuantity{source_, std::move(fields)},
          QuantityBasis(quantity,
                        DomainGeometry(domain)->GetCoordinateSystem())));
  }

private:
  // The domain of fields. GPEC's equilibrium and perturbation interpolate on
  // grids of their own (gpec_magnetic_field::eval), so its domains are the
  // part's (a sum's: Total, the intersection, if the parts differ) and,
  // for a perturbation, whether it is the vacuum field (time slice 0) or the
  // total; the fields of every other format share one domain.
  struct Domain
  {
    Part part = Part::Total;
    bool vacuum = false;

    auto operator<=>(const Domain&) const = default;
  };

  [[nodiscard]] Domain DomainOf(const std::vector<SumTerm>& terms) const
  {
    if (source_->GetFormat() != Format::GPEC) {
      return {};
    }
    fio_option_list defaults;
    source_->Get().get_field_options(&defaults);
    int default_timeslice = 0;
    defaults.get_option(FIO_TIMESLICE, &default_timeslice);
    bool equilibrium = false;
    bool perturbed = false;
    std::optional<bool> vacuum;
    for (const auto& term : terms) {
      const Part part = term.options.part.value_or(Part::Total);
      equilibrium = equilibrium || part != Part::Perturbed;
      if (part == Part::Equilibrium) {
        continue;
      }
      perturbed = true;
      const bool term_vacuum =
        term.options.timeslice.value_or(default_timeslice) == 0;
      if (vacuum && *vacuum != term_vacuum) {
        throw UnsupportedError(
          "pcms::fusion::CreateSum: the vacuum and the total perturbation "
          "of GPEC sources are on different grids");
      }
      vacuum = term_vacuum;
    }
    return {equilibrium && perturbed ? Part::Total
            : equilibrium            ? Part::Equilibrium
                                     : Part::Perturbed,
            vacuum.value_or(false)};
  }

  // The geometry of a domain: for GPEC, whose domains differ, probed with
  // the domain's magnetic field.
  const std::shared_ptr<const FusionIOGeometry>& DomainGeometry(
    const Domain& domain) const
  {
    auto& geometry = geometries_[domain];
    if (geometry == nullptr) {
      std::shared_ptr<fio_field> probe;
      if (source_->GetFormat() == Format::GPEC) {
        fio_option_list options;
        source_->Get().get_field_options(&options);
        options.set_option(FIO_PART, FusionIOPart(domain.part));
        options.set_option(FIO_TIMESLICE, domain.vacuum ? 0 : 1);
        probe = source_->GetField(Quantity::MagneticField, options);
      }
      geometry = std::make_shared<FusionIOGeometry>(source_, std::move(probe));
    }
    return geometry;
  }

  // The source's field of a quantity with `options`.
  FusionIOFieldPtr Field(Quantity quantity, const Options& options) const
  {
    source_->RequireProvided(quantity);
    fio_option_list fio_options;
    source_->Get().get_field_options(&fio_options);
    // fio_option_list::set_option: 1 if the source does not take the option,
    // 2 if the value is of another type
    const auto set = [&](const char* name, int option, const auto& value) {
      const int status = fio_options.set_option(option, value);
      if (status != 0) {
        throw InvalidOptionError(
          "pcms::fusion: the " + std::string(name) + " option " +
          (status == 1 ? "is not supported" : "has the wrong type") +
          " for \"" + std::string(Name(quantity)) + "\" of " +
          std::string(FormatName(source_->GetFormat())) + " sources");
      }
    };
    if (options.timeslice) {
      set("timeslice", FIO_TIMESLICE, *options.timeslice);
    }
    if (options.part) {
      set("part", FIO_PART, FusionIOPart(*options.part));
    }
    if (options.species) {
      set("species", FIO_SPECIES, FusionIOSpecies(*options.species));
    }
    if (options.linear_scale) {
      set("linear_scale", FIO_LINEAR_SCALE, *options.linear_scale);
    }
    if (options.phase) {
      set("phase", FIO_PHASE, *options.phase);
    }
    return source_->GetField(quantity, fio_options);
  }

  // The space of a representation on a domain: component count and whether
  // Fusion-IO provides the derivatives.
  const std::shared_ptr<const FunctionSpace>& Space(const Domain& domain,
                                                    int num_components,
                                                    bool derivatives) const
  {
    auto& space = spaces_[{domain, num_components, derivatives}];
    if (space == nullptr) {
      space = CreateFusionIOSpace(DomainGeometry(domain), num_components,
                                  derivatives);
    }
    return space;
  }

  std::shared_ptr<FusionIOSource> source_;
  mutable std::map<Domain, std::shared_ptr<const FusionIOGeometry>> geometries_;
  mutable std::map<std::tuple<Domain, int, bool>,
                   std::shared_ptr<const FunctionSpace>>
    spaces_;
};

} // namespace

Function<Real> CreateSourceSum(Quantity quantity,
                               const std::vector<SumTerm>& terms)
{
  const Source& source = *terms.front().source;
  if (const auto* wrapped = dynamic_cast<const FusionIOFileSource*>(&source)) {
    return wrapped->CreateSum(quantity, terms);
  }
#ifdef PCMS_FUSION_ENABLE_NATIVE
  if (auto sum = CreateM3DC1NativeSum(quantity, terms)) {
    return *std::move(sum);
  }
#endif
  throw UnsupportedError(
    "pcms::fusion::CreateSum: the source does not sum quantities");
}

} // namespace pcms::fusion::detail

namespace pcms::fusion
{

std::shared_ptr<Source> Open(Format format, const std::string& path,
                             std::optional<Evaluation> evaluation)
{
  auto source = detail::OpenFusionIOSource(format, path);
  auto wrapped = std::make_shared<detail::FusionIOFileSource>(source);
  if (evaluation == Evaluation::FusionIO) {
    return wrapped;
  }
#ifdef PCMS_FUSION_ENABLE_NATIVE
  if (!evaluation && !detail::EvaluatesNatively(*source)) {
    return wrapped;
  }
  if (format != Format::M3DC1) {
    throw UnsupportedError(
      "pcms::fusion::Open: only M3D-C1 sources are evaluated natively");
  }
  return detail::CreateM3DC1NativeSource(std::move(source), std::move(wrapped),
                                         path);
#else
  if (!evaluation) {
    return wrapped;
  }
  throw UnsupportedError(
    "pcms::fusion::Open: Fusion-IO was built without native "
    "evaluation (PCMS_FUSION_ENABLE_NATIVE)");
#endif
}

} // namespace pcms::fusion
