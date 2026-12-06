#include "m3dc1_native.hpp"
#include "fusion_io_source.hpp"
#include "host_evaluation.hpp"
#include "quantity.hpp"
#include "pcms/utility/memory_spaces.hpp"
#include <hdf5.h>
#include <algorithm>
#include <cstdlib>
#include <array>
#include <cmath>
#include <map>
#include <numbers>
#include <string>
#include <tuple>
#include <typeinfo>
#include <utility>
#include <vector>

namespace pcms::fusion::detail
{

using namespace pcms;

namespace
{

// Local versions of PCMS's internal ForEach and ReserveRows (not API).

/// Runs `functor(i)` for every i in [0, n): as a plain loop on the calling
/// thread where device memory is host memory and n is at most 256 (opening a
/// parallel region costs more), else as a kernel.
template <typename Functor>
void ForEach(const char* label, LO n, const Functor& functor)
{
  if (Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                 DeviceMemorySpace>::accessible &&
      n <= 256) {
    for (LO i = 0; i < n; ++i) {
      functor(i);
    }
    return;
  }
  Kokkos::parallel_for(
    label, Kokkos::RangePolicy<DeviceMemorySpace::execution_space>(0, n),
    functor);
}

/// Makes `storage` hold at least `rows` entries, reallocating it,
/// uninitialized, when it does not.
template <typename T>
void ReserveRows(Kokkos::View<T*, DeviceMemorySpace>& storage,
                 const std::string& label, size_t rows)
{
  if (storage.extent(0) < rows) {
    storage = Kokkos::View<T*, DeviceMemorySpace>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, label), rows);
  }
}

/// m3dc1_field::nbasis: the terms xi^mi eta^ni of an element's polynomial
constexpr int NumBasis = 20;

/// Columns of M3DC1NativeMesh::Frames
constexpr int FrameX = 0, FrameZ = 1, FrameCo = 2, FrameSn = 3, FrameB = 4;
constexpr int NumFrameColumns = 5;

/// Coefficients of a field: [element][term], the m3dc1_field's data.
using Coefficients =
  Kokkos::View<const Real**, Kokkos::LayoutRight, DeviceMemorySpace>;

/// m3dc1_field::eval of the polynomial of element coefficients `c` at the
/// local coordinates (xi, eta) of an element rotated by (co, sn), with
/// GET_VAL, GET_DVAL (order >= 1) and GET_DDVAL (order >= 2): val is OP_1,
/// OP_DR, OP_DZ, OP_DRR, OP_DRZ, OP_DZZ. The arithmetic is 1.x's, term by
/// term, so the results are 1.x's up to the compiler's contraction of
/// multiply-adds.
KOKKOS_INLINE_FUNCTION void EvaluatePolynomial(const Real* c, Real xi, Real eta,
                                               Real co, Real sn, int order,
                                               Real* val)
{
  // m3dc1_field::mi, m3dc1_field::ni
  constexpr int mi[NumBasis] = {0, 1, 0, 2, 1, 0, 3, 2, 1, 0,
                                4, 3, 2, 1, 0, 5, 3, 2, 1, 0};
  constexpr int ni[NumBasis] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3,
                                0, 1, 2, 3, 4, 0, 2, 3, 4, 5};
  // xip[i] = xi^i for i in [-2, 5], with xi^-1 = xi^-2 = 1 as in 1.x (they
  // are multiplied by zero)
  Real xipow[8];
  Real etapow[8];
  Real* xip = &xipow[2];
  Real* etap = &etapow[2];
  for (int i = -2; i <= 0; ++i) {
    xip[i] = 1.;
    etap[i] = 1.;
  }
  for (int i = 1; i <= 5; ++i) {
    xip[i] = xip[i - 1] * xi;
    etap[i] = etap[i - 1] * eta;
  }
  for (int i = 0; i < 6; ++i) {
    val[i] = 0.;
  }
  const Real co2 = co * co;
  const Real sn2 = sn * sn;
  const Real cosn = co * sn;
  for (int p = 0; p < NumBasis; ++p) {
    val[0] = val[0] + c[p] * xip[mi[p]] * etap[ni[p]];
    if (order >= 1) {
      Real temp = c[p] * mi[p] * xip[mi[p] - 1] * etap[ni[p]];
      val[1] += co * temp;
      val[2] += sn * temp;
      temp = c[p] * ni[p] * xip[mi[p]] * etap[ni[p] - 1];
      val[1] -= sn * temp;
      val[2] += co * temp;
    }
    if (order >= 2) {
      Real temp = c[p] * (mi[p] - 1) * mi[p] * xip[mi[p] - 2] * etap[ni[p]];
      val[3] += co2 * temp;
      val[4] += cosn * temp;
      val[5] += sn2 * temp;
      temp = c[p] * mi[p] * ni[p] * xip[mi[p] - 1] * etap[ni[p] - 1];
      val[3] -= 2. * cosn * temp;
      val[4] += (co2 - sn2) * temp;
      val[5] += 2. * cosn * temp;
      temp = c[p] * (ni[p] - 1) * ni[p] * xip[mi[p]] * etap[ni[p] - 2];
      val[3] += sn2 * temp;
      val[4] -= cosn * temp;
      val[5] += co2 * temp;
    }
  }
}

/// A stored field on the device: an m3dc1_field's coefficients, or an
/// m3dc1_complex_field's real and imaginary ones and its toroidal wave number
/// kphi = 2 pi ntor / period, or a sum of those (see SumFields).
struct NativeField
{
  Coefficients real;
  /// empty for a real field (or a complex one of toroidal mode 0, which
  /// evaluates to its real part)
  Coefficients imag;
  Real kphi = 0.;
  /// a sum's real fields, added to its toroidal mode; else empty
  Coefficients axisymmetric;

  // called in kernels
  [[nodiscard]] KOKKOS_INLINE_FUNCTION bool Empty() const noexcept
  {
    return real.extent(0) == 0;
  }
};

/// m3dc1_field::eval or m3dc1_complex_field::eval of `field` in element e at
/// (xi, eta) and the toroidal angle phi (the point's minus the phase): val as
/// EvaluatePolynomial, pval the phi derivatives of its entries (OP_DP,
/// OP_DRP, OP_DZP, ...) and ppval their second (OP_DPP, OP_DRPP, ...); the phi
/// derivatives are zero for real fields, as in 1.x. A sum's axisymmetric part
/// adds to val.
KOKKOS_INLINE_FUNCTION void EvaluateField(const NativeField& field, LO e,
                                          Real xi, Real eta, Real co, Real sn,
                                          Real phi, int order, Real* val,
                                          Real* pval, Real* ppval)
{
  EvaluatePolynomial(&field.real(e, 0), xi, eta, co, sn, order, val);
  if (field.imag.extent(0) == 0) {
    for (int j = 0; j < 6; ++j) {
      pval[j] = 0.;
      ppval[j] = 0.;
    }
    return;
  }
  Real vr[6];
  Real vi[6];
  for (int j = 0; j < 6; ++j) {
    vr[j] = val[j];
  }
  EvaluatePolynomial(&field.imag(e, 0), xi, eta, co, sn, order, vi);
  const Real c = Kokkos::cos(phi * field.kphi);
  const Real s = Kokkos::sin(phi * field.kphi);
  for (int j = 0; j < 6; ++j) {
    val[j] = vr[j] * c - vi[j] * s;
    pval[j] = -field.kphi * (vi[j] * c + vr[j] * s);
  }
  for (int j = 0; j < 6; ++j) {
    ppval[j] = -field.kphi * field.kphi * val[j];
  }
  if (field.axisymmetric.extent(0) != 0) {
    EvaluatePolynomial(&field.axisymmetric(e, 0), xi, eta, co, sn, order, vr);
    for (int j = 0; j < 6; ++j) {
      val[j] += vr[j];
    }
  }
}

/// A term of SumFields: `field` times `scale`, evaluated at phi - `phase`.
struct ScaledField
{
  NativeField field;
  Real scale = 1.;
  Real phase = 0.;
};

using DeviceCoefficients =
  Kokkos::View<Real**, Kokkos::LayoutRight, DeviceMemorySpace>;

/// sum += a x + b y, with `sum` allocated (zero) on first use; y may be empty
/// when b is 0.
void Accumulate(DeviceCoefficients& sum, const Coefficients& x,
                const Coefficients& y, Real a, Real b)
{
  if (sum.extent(0) == 0) {
    sum =
      DeviceCoefficients("m3dc1_coefficients_sum", x.extent(0), x.extent(1));
  }
  const DeviceCoefficients target = sum;
  const bool with_y = b != 0.;
  Kokkos::parallel_for(
    "pcms::fusion::Accumulate",
    Kokkos::MDRangePolicy<DeviceMemorySpace::execution_space, Kokkos::Rank<2>>(
      {0, 0},
      {static_cast<int64_t>(x.extent(0)), static_cast<int64_t>(x.extent(1))}),
    KOKKOS_LAMBDA(const int64_t e, const int64_t j) {
      target(e, j) += a * x(e, j) + (with_y ? b * y(e, j) : 0.);
    });
}

/// The sum of the terms as one field: their real fields summed, and their
/// toroidal modes, which must have one kphi, rotated by their phases
/// (evaluating at phi - phase rotates (real, imag) by kphi phase) and summed.
NativeField SumFields(const std::vector<ScaledField>& terms)
{
  DeviceCoefficients axisymmetric, real, imag;
  NativeField sum;
  for (const auto& term : terms) {
    const NativeField& f = term.field;
    if (f.imag.extent(0) == 0) {
      Accumulate(axisymmetric, f.real, f.imag, term.scale, 0.);
      continue;
    }
    if (real.extent(0) != 0 && f.kphi != sum.kphi) {
      throw UnsupportedError(
        "pcms::fusion::CreateSum: native sums of fields of "
        "different toroidal modes are not supported");
    }
    sum.kphi = f.kphi;
    const Real c = term.scale * std::cos(f.kphi * term.phase);
    const Real s = term.scale * std::sin(f.kphi * term.phase);
    Accumulate(real, f.real, f.imag, c, s);
    Accumulate(imag, f.imag, f.real, c, -s);
  }
  if (real.extent(0) == 0) {
    sum.real = axisymmetric;
    return sum;
  }
  sum.real = real;
  sum.imag = imag;
  sum.axisymmetric = axisymmetric;
  return sum;
}

/// How a native quantity combines its stored fields.
enum class NativeKind
{
  Scalar,
  MagneticField,
  ElectricField,
  VectorPotential,
  CurrentDensity,
  FluidVelocity
};

/// Stored fields per native quantity, at most.
constexpr int NumSlots = 3;

/// A native quantity. A scalar is (linfac * field + equilibrium - offset) *
/// factor, as m3dc1_scalar_field::eval, and its derivatives the same without
/// the offset (m3dc1_scalar_field::eval_deriv). The magnetic field is
/// m3dc1_magnetic_field::eval with the fields psi, I and f:
///   B_R   = -(dpsi/dZ) / r - d2f/dRdphi
///   B_phi =  I / r
///   B_Z   =  (dpsi/dR) / r - d2f/dZdphi
/// (r = R for toroidal files, 1 otherwise; with ifprime, f is f' and its R
/// and Z derivatives replace those), each term of the perturbation times
/// linfac and the equilibrium's psi and I terms added, times factor (B0).
/// The other vectors follow their m3dc1_fio_field's eval alike:
/// - electric field (E_R, E_PHI, E_Z): the stored components;
/// - vector potential (psi, -, f): A_R = r df/dZ, A_phi = psi / r,
///   A_Z = -r df/dR - log_term ln(r);
/// - current density (psi, I, f):
///   J_R   =  d2psi/dRdphi / r^2 - dI/dZ / r - d3f/dZdphi2 / r
///   J_phi = -(d2psi/dR2 + d2psi/dZ2) / r + dpsi/dR / r^2 (toroidal)
///   J_Z   =  d2psi/dZdphi / r^2 + dI/dR / r + d3f/dRdphi2 / r
///   (with ifprime, f' and d2f'/dZdphi, d2f'/dRdphi);
/// - fluid velocity (phi, V, chi): V_R = -dphi/dZ r + dchi/dR / r^2,
///   V_phi = V r, V_Z = dphi/dR r + dchi/dZ / r^2.
/// Fields are evaluated at the point's phi minus the phase.
/// Unlike 1.x, the fluid velocity adds its equilibrium and takes the phase,
/// and the vector potential's log term is in every part but the perturbed.
struct NativeQuantity
{
  NativeKind kind = NativeKind::Scalar;
  /// the stored fields of the time slice (a scalar's first); empty where the
  /// quantity has none or 1.x does not take it (f without use_f)
  NativeField fields[NumSlots];
  /// their equilibria where 1.x adds them (eqsub), otherwise empty
  NativeField equilibria[NumSlots];
  bool fprime = false;
  Real linfac = 1.;
  Real offset = 0.;
  Real factor = 1.;
  Real phase = 0.;
  bool toroidal = true;
  /// the vector potential's B_T R_0 of the equilibrium (toroidal files,
  /// all parts but the perturbed)
  Real log_term = 0.;
};

/// A native quantity as field data; PCMS holds no values.
class NativeQuantityData final : public FieldData<Real>
{
public:
  NativeQuantityData(NativeQuantity quantity, ValueBasis basis)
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

  NativeQuantity quantity;

private:
  ValueBasis basis_;
};

/// M3DC1Binding::Locate's kernels. They are free functions because nvcc
/// does not take an extended lambda in a private member function.
/// ProjectToPlane writes the (R, Z) and phi of the n points.
template <typename Points, typename RZ, typename Phi>
void ProjectToPlane(LO n, const Points& points, const RZ& rz, const Phi& phi)
{
  ForEach(
    "M3DC1Binding::Project", n, KOKKOS_LAMBDA(const LO i) {
      rz(i, 0) = points(i, 0);
      rz(i, 1) = points(i, 2);
      phi(i) = points(i, 1);
    });
}

} // namespace

/// Whether (x, z) is in triangle `t` or within `tolerance` of its edges.
KOKKOS_INLINE_FUNCTION bool InTriangle(const Simplex<2>& t, Real x, Real z,
                                       Real tolerance)
{
  const auto& v = t.vertices;
  const Real twice_area = (v[1][0] - v[0][0]) * (v[2][1] - v[0][1]) -
                          (v[1][1] - v[0][1]) * (v[2][0] - v[0][0]);
  const Real orientation = twice_area < 0 ? -1. : 1.;
  for (int k = 0; k < 3; ++k) {
    const auto& a = v[k];
    const auto& b = v[(k + 1) % 3];
    const Real ex = b[0] - a[0];
    const Real ez = b[1] - a[1];
    // the distance of the point inside the edge, times the edge's length
    const Real inside = orientation * (ex * (z - a[1]) - ez * (x - a[0]));
    if (inside < -tolerance * Kokkos::sqrt(ex * ex + ez * ez)) {
      return false;
    }
  }
  return true;
}

LO LocateInElementTriangles(Kokkos::View<const Real* [2]> rz,
                            Kokkos::View<const Simplex<2>*> triangles,
                            const CandidateMap<2>& map, Real tolerance,
                            bool warm,
                            Kokkos::View<LO*, DeviceMemorySpace> elements)
{
  const auto grid = map.GetGrid();
  const auto row_map = map.GetBins().row_map;
  const auto entries = map.GetBins().entries;
  const auto num_triangles = static_cast<LO>(triangles.extent(0));
  LO missing = 0;
  Kokkos::parallel_reduce(
    "M3DC1Binding::LocateInElementTriangles",
    Kokkos::RangePolicy<DeviceMemorySpace::execution_space>(
      0, static_cast<LO>(rz.extent(0))),
    KOKKOS_LAMBDA(const LO i, LO& sum) {
      const Real x = rz(i, 0);
      const Real z = rz(i, 1);
      if (warm) {
        const LO previous = elements(i);
        if (previous >= 0 && previous < num_triangles &&
            InTriangle(triangles(previous), x, z, tolerance)) {
          return;
        }
      }
      const LO cell = grid.ClosestCellID(Kokkos::Array<Real, 2>{x, z});
      LO found = -1;
      for (auto k = row_map(cell); k < row_map(cell + 1); ++k) {
        const LO e = entries(k);
        if (InTriangle(triangles(e), x, z, tolerance)) {
          found = e;
          break;
        }
      }
      elements(i) = found;
      sum += found < 0 ? 1 : 0;
    },
    missing);
  return missing;
}

/// The found mask of points whose element is not -1.
Kokkos::View<bool*, DeviceMemorySpace> FoundOf(
  Kokkos::View<const LO*, DeviceMemorySpace> elements)
{
  const auto n = static_cast<LO>(elements.extent(0));
  Kokkos::View<bool*, DeviceMemorySpace> found(
    Kokkos::view_alloc(Kokkos::WithoutInitializing, "m3dc1_found"), n);
  ForEach(
    "M3DC1Binding::FoundOf", n,
    KOKKOS_LAMBDA(const LO i) { found(i) = elements(i) >= 0; });
  return found;
}

/// The element of each found point: `elements` (per point) at `found`.
Kokkos::View<const LO*, DeviceMemorySpace> FoundElements(
  Kokkos::View<const LO*, DeviceMemorySpace> found,
  Kokkos::View<const LO*, DeviceMemorySpace> elements)
{
  const auto n = static_cast<LO>(found.extent(0));
  Kokkos::View<LO*, DeviceMemorySpace> of_found(
    Kokkos::view_alloc(Kokkos::WithoutInitializing, "m3dc1_found_elements"), n);
  ForEach(
    "M3DC1Binding::FoundElements", n,
    KOKKOS_LAMBDA(const LO k) { of_found(k) = elements(found(k)); });
  return of_found;
}

namespace
{

/// Points of M3DC1Geometry: the (R, Z) projection of the points located in
/// the native mesh's triangles, and each point's phi. The found points are
/// the projection's.
class M3DC1Binding final : public BoundPoints
{
public:
  M3DC1Binding(std::shared_ptr<const Geometry> geometry,
               const BindRequest& request,
               std::shared_ptr<const M3DC1NativeMesh> mesh)
    : BoundPoints(std::move(geometry), request), mesh_(std::move(mesh))
  {
    Locate();
  }

  /// The (R, Z) of every point.
  [[nodiscard]] Rank2View<const Real, DeviceMemorySpace> PlanePoints() const
  {
    // the default layouts of the device: Kokkos's of rz_, PCMS's of Rank2View
    return Rank2View<const Real, DeviceMemorySpace>(
      rz_.data(), static_cast<size_t>(NumPoints()), size_t{2});
  }

  /// The element of each found point.
  [[nodiscard]] Kokkos::View<const LO*, DeviceMemorySpace> Elements()
    const noexcept
  {
    return elements_;
  }

  /// phi of every point
  [[nodiscard]] Kokkos::View<const Real*, DeviceMemorySpace> Phi()
    const noexcept
  {
    return Kokkos::subview(phi_, Kokkos::make_pair(LO{0}, NumPoints()));
  }

protected:
  void RebindImpl() override { Locate(); }

  [[nodiscard]] bool UnsharedImpl() const noexcept override
  {
    // elements_ is point_elements_ when every point is found
    const int own_elements =
      elements_.data() == point_elements_.data() && elements_.data() != nullptr
        ? 2
        : 1;
    return rz_.use_count() <= 1 && phi_.use_count() <= 1 &&
           elements_.use_count() <= own_elements &&
           point_elements_.use_count() <= own_elements;
  }

private:
  // Projects the points to (R, Z), tests the projection against the
  // candidate triangles, starting from the previous elements when the number
  // of points is unchanged, and takes its found points.
  void Locate()
  {
    const LO n = NumPoints();
    ReserveRows(phi_, "m3dc1_phi", static_cast<size_t>(n));
    const bool warm = rz_.extent(0) == static_cast<size_t>(n) &&
                      point_elements_.extent(0) == static_cast<size_t>(n);
    if (!warm) {
      rz_ = Kokkos::View<Real* [2]>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "m3dc1_rz"), n);
      point_elements_ = Kokkos::View<LO*, DeviceMemorySpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "m3dc1_elements"), n);
    }
    ProjectToPlane(n, LocatedPointValues(), rz_, phi_);
    if (LocateInElementTriangles(
          rz_, mesh_->GetTriangles(), mesh_->GetCandidateMap(),
          mesh_->SearchTolerance(), warm, point_elements_) == 0) {
      elements_ = point_elements_;
      return;
    }
    SetFound(FoundOf(point_elements_));
    elements_ = FoundElements(FoundPoints(), point_elements_);
  }

  std::shared_ptr<const M3DC1NativeMesh> mesh_;
  Kokkos::View<Real* [2]> rz_;
  Kokkos::View<LO*, DeviceMemorySpace> point_elements_;
  Kokkos::View<Real*, DeviceMemorySpace> phi_;
  Kokkos::View<const LO*, DeviceMemorySpace> elements_;
};

/// (R, phi, Z) points on the native mesh of an axisymmetric M3D-C1 domain:
/// CylindricalRThetaZ, as Fusion-IO's (R, phi, Z), with phi = theta. Bind
/// locates the points' (R, Z) projection in the mesh's triangles and keeps
/// phi. OwnerHints are ignored (they would name the mesh's elements,
/// which this geometry does not expose), and
/// NEAREST_BOUNDARY is not supported.
class M3DC1Geometry final : public Geometry
{
public:
  M3DC1Geometry(std::shared_ptr<const M3DC1NativeMesh> mesh,
                std::shared_ptr<const CoordinateSystem> system)
    : mesh_(std::move(mesh)), system_(std::move(system))
  {
  }

  [[nodiscard]] const std::shared_ptr<const CoordinateSystem>&
  GetCoordinateSystem() const noexcept override
  {
    return system_;
  }

protected:
  [[nodiscard]] std::shared_ptr<BoundPoints> BindImpl(
    const BindRequest& request) const override
  {
    return std::make_shared<M3DC1Binding>(shared_from_this(), request, mesh_);
  }

  // phi starts at 0, as Fusion-IO 1.x's [0, period)
  [[nodiscard]] Real DomainStart(int /*axis*/) const override { return 0.0; }

private:
  std::shared_ptr<const M3DC1NativeMesh> mesh_;
  std::shared_ptr<const CoordinateSystem> system_;
};

/// The M3DC1NativeEvaluator kernel: `q` at the found points of a binding
/// (rz and phis of every point, the element of each found one), the value
/// (order 0), gradient (1) or Hessian (2). A free function because nvcc does
/// not take an extended lambda in a protected member function.
template <typename Out, typename RZ, typename Phi, typename Found,
          typename Elements, typename Frames>
void EvaluateNative(const NativeQuantity& q, int order, const Out& out,
                    const RZ& rz, const Phi& phis, const Found& found,
                    const Elements& elements, const Frames& frames)
{
  ForEach(
    "M3DC1NativeEvaluator", static_cast<LO>(found.extent(0)),
    KOKKOS_LAMBDA(const LO k) {
      const LO i = found(k);
      const LO e = elements(k);
      const Real co = frames(e, FrameCo);
      const Real sn = frames(e, FrameSn);
      const Real R = rz(i, 0);
      // m3dc1_mesh::global_to_local
      const Real dx = R - frames(e, FrameX);
      const Real dz = rz(i, 1) - frames(e, FrameZ);
      const Real xi = dx * co + dz * sn - frames(e, FrameB);
      const Real eta = -dx * sn + dz * co;
      const Real phi = phis(i) - q.phase;
      const bool eqsub = !q.equilibria[0].Empty();
      Real v1[6], p1[6], pp1[6];
      Real v0[6], p0[6], pp0[6];
      if (q.kind == NativeKind::MagneticField) {
        const Real r = q.toroidal ? R : 1.;
        Real b[3];
        EvaluateField(q.fields[0], e, xi, eta, co, sn, phi, 1, v1, p1, pp1);
        b[0] = -q.linfac * v1[2] / r;
        b[2] = q.linfac * v1[1] / r;
        EvaluateField(q.fields[1], e, xi, eta, co, sn, phi, 0, v1, p1, pp1);
        b[1] = q.linfac * v1[0] / r;
        if (!q.fields[2].Empty()) {
          EvaluateField(q.fields[2], e, xi, eta, co, sn, phi, 1, v1, p1, pp1);
          b[0] -= q.linfac * (q.fprime ? v1[1] : p1[1]);
          b[2] -= q.linfac * (q.fprime ? v1[2] : p1[2]);
        }
        if (eqsub) {
          EvaluateField(q.equilibria[0], e, xi, eta, co, sn, phi, 1, v0, p0,
                        pp0);
          b[0] -= v0[2] / r;
          b[2] += v0[1] / r;
          EvaluateField(q.equilibria[1], e, xi, eta, co, sn, phi, 0, v0, p0,
                        pp0);
          b[1] += v0[0] / r;
        }
        for (int c = 0; c < 3; ++c) {
          out(i, c) = b[c] * q.factor;
        }
        return;
      }
      if (q.kind != NativeKind::Scalar) {
        const Real r = q.toroidal ? R : 1.;
        Real a[3] = {0., 0., 0.};
        if (q.kind == NativeKind::ElectricField) {
          for (int c = 0; c < 3; ++c) {
            EvaluateField(q.fields[c], e, xi, eta, co, sn, phi, 0, v1, p1, pp1);
            a[c] = q.linfac * v1[0];
            if (!q.equilibria[c].Empty()) {
              EvaluateField(q.equilibria[c], e, xi, eta, co, sn, phi, 0, v0, p0,
                            pp0);
              a[c] += v0[0];
            }
          }
        } else if (q.kind == NativeKind::VectorPotential) {
          EvaluateField(q.fields[0], e, xi, eta, co, sn, phi, 0, v1, p1, pp1);
          a[1] = q.linfac * v1[0] / r;
          if (!q.fields[2].Empty()) {
            EvaluateField(q.fields[2], e, xi, eta, co, sn, phi, 1, v1, p1, pp1);
            a[0] = q.linfac * r * v1[2];
            a[2] = -q.linfac * r * v1[1];
          }
          if (eqsub) {
            EvaluateField(q.equilibria[0], e, xi, eta, co, sn, phi, 0, v0, p0,
                          pp0);
            a[1] += v0[0] / r;
          }
          if (q.log_term != 0.) {
            a[2] -= q.log_term * Kokkos::log(r);
          }
        } else if (q.kind == NativeKind::CurrentDensity) {
          EvaluateField(q.fields[0], e, xi, eta, co, sn, phi, 2, v1, p1, pp1);
          a[0] = q.linfac * p1[1] / (r * r);
          a[2] = q.linfac * p1[2] / (r * r);
          a[1] = -q.linfac * (v1[3] + v1[5]) / r;
          if (q.toroidal) {
            a[1] += q.linfac * v1[1] / (r * r);
          }
          EvaluateField(q.fields[1], e, xi, eta, co, sn, phi, 1, v1, p1, pp1);
          a[0] -= q.linfac * v1[2] / r;
          a[2] += q.linfac * v1[1] / r;
          if (!q.fields[2].Empty()) {
            EvaluateField(q.fields[2], e, xi, eta, co, sn, phi, 1, v1, p1, pp1);
            a[0] -= q.linfac * (q.fprime ? p1[2] : pp1[2]) / r;
            a[2] += q.linfac * (q.fprime ? p1[1] : pp1[1]) / r;
          }
          if (eqsub) {
            EvaluateField(q.equilibria[0], e, xi, eta, co, sn, phi, 2, v0, p0,
                          pp0);
            a[0] += p0[1] / (r * r);
            a[2] += p0[2] / (r * r);
            a[1] -= (v0[3] + v0[5]) / r;
            if (q.toroidal) {
              a[1] += v0[1] / (r * r);
            }
            EvaluateField(q.equilibria[1], e, xi, eta, co, sn, phi, 1, v0, p0,
                          pp0);
            a[0] -= v0[2] / r;
            a[2] += v0[1] / r;
          }
        } else {
          EvaluateField(q.fields[0], e, xi, eta, co, sn, phi, 1, v1, p1, pp1);
          a[0] = -q.linfac * v1[2] * r;
          a[2] = q.linfac * v1[1] * r;
          EvaluateField(q.fields[1], e, xi, eta, co, sn, phi, 0, v1, p1, pp1);
          a[1] = q.linfac * v1[0] * r;
          EvaluateField(q.fields[2], e, xi, eta, co, sn, phi, 1, v1, p1, pp1);
          a[0] += q.linfac * v1[1] / (r * r);
          a[2] += q.linfac * v1[2] / (r * r);
          if (eqsub) {
            EvaluateField(q.equilibria[0], e, xi, eta, co, sn, phi, 1, v0, p0,
                          pp0);
            a[0] -= v0[2] * r;
            a[2] += v0[1] * r;
            EvaluateField(q.equilibria[1], e, xi, eta, co, sn, phi, 0, v0, p0,
                          pp0);
            a[1] += v0[0] * r;
            EvaluateField(q.equilibria[2], e, xi, eta, co, sn, phi, 1, v0, p0,
                          pp0);
            a[0] += v0[1] / (r * r);
            a[2] += v0[2] / (r * r);
          }
        }
        for (int c = 0; c < 3; ++c) {
          out(i, c) = a[c] * q.factor;
        }
        return;
      }
      EvaluateField(q.fields[0], e, xi, eta, co, sn, phi, order, v1, p1, pp1);
      if (eqsub) {
        EvaluateField(q.equilibria[0], e, xi, eta, co, sn, phi, order, v0, p0,
                      pp0);
      }
      // m3dc1_scalar_field: linfac times the field plus the equilibrium,
      // times the factor
      const auto scaled = [&](Real perturbed, Real equilibrium) {
        Real v = q.linfac * perturbed;
        if (eqsub) {
          v += equilibrium;
        }
        return v * q.factor;
      };
      if (order == 0) {
        Real v = q.linfac * v1[0];
        if (eqsub) {
          v += v0[0];
        }
        v -= q.offset;
        v *= q.factor;
        out(i, 0) = v;
        return;
      }
      const Real f_r = scaled(v1[1], v0[1]);
      const Real f_phi = scaled(p1[0], p0[0]);
      const Real f_z = scaled(v1[2], v0[2]);
      if (order == 1) {
        // the partials along (R, phi, Z)
        out(i, 0) = f_r;
        out(i, 1) = f_phi;
        out(i, 2) = f_z;
        return;
      }
      // The Hessian's physical components in (R, phi, Z): the coordinate
      // second derivatives less the connection's terms, over the scale
      // factors (1, R, 1).
      const Real f_rr = scaled(v1[3], v0[3]);
      const Real f_rz = scaled(v1[4], v0[4]);
      const Real f_zz = scaled(v1[5], v0[5]);
      const Real f_rphi = scaled(p1[1], p0[1]);
      const Real f_zphi = scaled(p1[2], p0[2]);
      const Real f_phiphi = scaled(pp1[0], pp0[0]);
      const Real h_rphi = f_rphi / R - f_phi / (R * R);
      const Real h_phiz = f_zphi / R;
      const Real h_phiphi = f_phiphi / (R * R) + f_r / R;
      const Real h[9] = {f_rr,   h_rphi, f_rz,   h_rphi, h_phiphi,
                         h_phiz, f_rz,   h_phiz, f_zz};
      for (int c = 0; c < 9; ++c) {
        out(i, c) = h[c];
      }
    });
}

/// Evaluates native quantities at the points of an M3DC1Geometry binding:
/// the value, or for scalars the gradient (d/dR, d/dphi, d/dZ), natural
/// cylindrical components, or the Hessian (rows and columns R, phi, Z),
/// physical cylindrical components.
class M3DC1NativeEvaluator final : public PointEvaluator<Real>
{
public:
  M3DC1NativeEvaluator(std::shared_ptr<const M3DC1Binding> bound,
                       DifferentialOperator op,
                       std::shared_ptr<const FieldLayout> layout,
                       M3DC1NativeMesh::Frames frames)
    : PointEvaluator<Real>(bound, op, std::move(layout)),
      bound_(std::move(bound)),
      frames_(std::move(frames))
  {
  }

protected:
  [[nodiscard]] ValueBasis NativeBasis(const ValueBasis& stored) const override
  {
    if (Operator() != DifferentialOperator::Hessian) {
      return PointEvaluator<Real>::NativeBasis(stored);
    }
    if (stored.Rank() != 0) {
      throw pcms_error("M3DC1NativeEvaluator: the Hessian of a rank-" +
                       std::to_string(stored.Rank()) +
                       " field is not implemented");
    }
    return ValueBasis{
      bound_->GetGeometry()->GetCoordinateSystem(), ComponentScaling::Physical,
      VarianceSignature{Variance::Covariant, Variance::Covariant},
      stored.parity};
  }

  void EvaluateImpl(const Field<Real>& field,
                    ValueView<Real, DeviceMemorySpace> values) const override
  {
    const auto* data =
      dynamic_cast<const NativeQuantityData*>(&field.GetData());
    if (data == nullptr) {
      throw pcms_error("M3DC1NativeEvaluator: the field is not a native "
                       "M3D-C1 quantity");
    }
    const NativeQuantity q = data->quantity;
    const auto out = values.GetValues();
    const auto rz = bound_->PlanePoints();
    const auto phis = bound_->Phi();
    const auto found = bound_->FoundPoints();
    const auto elements = bound_->Elements();
    const int order = Operator() == DifferentialOperator::Value      ? 0
                      : Operator() == DifferentialOperator::Gradient ? 1
                                                                     : 2;
    EvaluateNative(q, order, out, rz, phis, found, elements, frames_);
  }

private:
  std::shared_ptr<const M3DC1Binding> bound_;
  M3DC1NativeMesh::Frames frames_;
};

/// The native quantities with `num_components` components on an
/// M3DC1Geometry: scalars (with Gradient and Hessian), or vectors (Value
/// only).
class M3DC1NativeSpace final : public FunctionSpace
{
public:
  M3DC1NativeSpace(std::shared_ptr<const M3DC1Geometry> geometry,
                   M3DC1NativeMesh::Frames frames, int num_components)
    : FunctionSpace(
        CreateEmptyLayout(geometry->GetCoordinateSystem(), num_components),
        nullptr, geometry),
      frames_(std::move(frames))
  {
  }

  [[nodiscard]] bool Supports(DifferentialOperator op) const noexcept override
  {
    return op == DifferentialOperator::Value ||
           (GetLayout()->GetNumComponents() == 1 &&
            (op == DifferentialOperator::Gradient ||
             op == DifferentialOperator::Hessian));
  }

protected:
  [[nodiscard]] FieldDataVariant CreateFieldData(
    Type /*storage_type*/, ValueBasis /*basis*/) const override
  {
    throw pcms_error("M3DC1NativeSpace: a value type does not name a "
                     "quantity; use Source::CreateFunction(quantity)");
  }

  void ValidateFieldData(const FieldDataVariant& data) const override
  {
    if (dynamic_cast<const NativeQuantityData*>(RealFieldData(data)) ==
        nullptr) {
      throw pcms_error(
        "M3DC1NativeSpace: the field data is not a native M3D-C1 quantity");
    }
    FunctionSpace::ValidateFieldData(data);
  }

private:
  PointEvaluatorVariant CreatePointEvaluatorImpl(
    Type value_type, std::shared_ptr<const BoundPoints> bound,
    DifferentialOperator op) const override
  {
    if (value_type != Type::Real) {
      throw pcms_error("M3DC1NativeSpace: only Real fields are evaluated");
    }
    auto binding = std::dynamic_pointer_cast<const M3DC1Binding>(bound);
    if (binding == nullptr) {
      throw pcms_error("M3DC1NativeSpace: the points were not bound on a "
                       "native M3D-C1 geometry");
    }
    return std::unique_ptr<PointEvaluator<Real>>(
      std::make_unique<M3DC1NativeEvaluator>(std::move(binding), op,
                                             GetLayout(), frames_));
  }

  M3DC1NativeMesh::Frames frames_;
};

/// Whether two M3D-C1 meshes have the same elements.
bool SameElements(const m3dc1_mesh& a, const m3dc1_mesh& b)
{
  const auto n = static_cast<size_t>(a.nelms);
  const auto same = [n](const double* x, const double* y) {
    return std::equal(x, x + n, y);
  };
  return a.nelms == b.nelms && same(a.a, b.a) && same(a.b, b.b) &&
         same(a.c, b.c) && same(a.co, b.co) && same(a.sn, b.sn) &&
         same(a.x, b.x) && same(a.z, b.z);
}

/// The (R, Z) corners of each element, three per element: local (-b, 0),
/// (a, 0), (0, c) through m3dc1_mesh::local_to_global.
std::vector<std::array<Real, 2>> FrameCorners(const m3dc1_mesh& m3dc1)
{
  const auto nelms = static_cast<size_t>(m3dc1.nelms);
  std::vector<std::array<Real, 2>> corners(3 * nelms);
  for (size_t e = 0; e < nelms; ++e) {
    const int i = static_cast<int>(e);
    const Real local[3][2] = {
      {-m3dc1.b[e], 0.}, {m3dc1.a[e], 0.}, {0., m3dc1.c[e]}};
    for (int k = 0; k < 3; ++k) {
      Real phi = 0.;
      m3dc1.local_to_global(i, local[k][0], 0., local[k][1],
                            &corners[3 * e + k][0], &phi,
                            &corners[3 * e + k][1]);
    }
  }
  return corners;
}

/// The search tolerance of native binds, see M3DC1NativeMesh::SearchTolerance.
Real NativeSearchTolerance(const m3dc1_mesh& m3dc1)
{
  const char* tolerance = std::getenv("PCMS_FUSION_NATIVE_SEARCH_TOLERANCE");
  if (tolerance != nullptr) {
    return std::stod(tolerance);
  }
  Real smallest = m3dc1.a[0] + m3dc1.b[0] + m3dc1.c[0];
  for (int e = 0; e < m3dc1.nelms; ++e) {
    smallest = std::min(smallest, m3dc1.a[e] + m3dc1.b[e] + m3dc1.c[e]);
  }
  return 1e-4 * smallest;
}

/// The elements of an M3D-C1 mesh as triangles of their frames' corners, and
/// those binned on a grid over their bounding box with as many divisions per
/// axis as PCMS's mesh searches.
std::pair<Kokkos::View<const Simplex<2>*>, CandidateMap<2>> BinTriangles(
  const m3dc1_mesh& m3dc1, Real tolerance)
{
  const auto corners = FrameCorners(m3dc1);
  const auto nelms = static_cast<size_t>(m3dc1.nelms);
  Kokkos::View<Simplex<2>*> triangles(
    Kokkos::view_alloc(Kokkos::WithoutInitializing, "m3dc1_triangles"), nelms);
  const auto host = Kokkos::create_mirror_view(triangles);
  std::array<Real, 2> low = corners[0], high = corners[0];
  for (size_t e = 0; e < nelms; ++e) {
    for (int k = 0; k < 3; ++k) {
      const auto& corner = corners[3 * e + static_cast<size_t>(k)];
      for (int d = 0; d < 2; ++d) {
        host(e).vertices[k][d] = corner[d];
        low[d] = std::min(low[d], corner[d]);
        high[d] = std::max(high[d], corner[d]);
      }
    }
  }
  Kokkos::deep_copy(triangles, host);
  // pcms::detail::DivisionsPerAxisForMesh<2>
  const auto divisions = std::max(
    static_cast<LO>(std::ceil(std::sqrt(static_cast<double>(nelms)))), LO{10});
  UniformGrid<2> grid;
  for (int d = 0; d < 2; ++d) {
    const Real pad = 1e-6 * (high[d] - low[d]) + tolerance;
    grid.bot_left[d] = low[d] - pad;
    grid.edge_length[d] = high[d] - low[d] + 2 * pad;
    grid.divisions[d] = divisions;
  }
  Kokkos::View<const Simplex<2>*> shapes = triangles;
  return {shapes, CreateCandidateMap(shapes, grid, tolerance)};
}

/// A stored field of a definition, weighted.
struct StoredTerm
{
  std::string name;
  Real weight = 1.;
};

/// What a native quantity reads, as m3dc1_source::get_field and the
/// m3dc1_fio_field's load: the stored fields of each slot of NativeQuantity
/// (a slot's terms are summed), its factors, and whether it is the
/// equilibrium only.
struct Definition
{
  NativeKind kind = NativeKind::Scalar;
  std::vector<StoredTerm> fields[NumSlots];
  /// the slot of f (or f'), read only where 1.x takes it (use_f); -1: none
  int toroidal_slot = -1;
  Real factor = 1.;
  Real offset = 0.;
  bool equilibrium_only = false;
  /// the normalized flux: factor and offset from the flux series
  bool flux_norm = false;
};

/// The options of a field as m3dc1_fio_field::load resolves them.
struct ResolvedOptions
{
  Part part = Part::Total;
  int time = 0;
  Real linfac = 1.;
  bool eqsub = false;
  bool use_f = false;
};

/// The quantities whose definition depends on Options::species.
constexpr bool NeedsSpecies(Quantity quantity)
{
  return quantity == Quantity::Pressure || quantity == Quantity::Density ||
         quantity == Quantity::Temperature || quantity == Quantity::Velocity;
}

/// An HDF5 file open read-only, to see which stored fields it has.
class StoredFile
{
public:
  explicit StoredFile(const std::string& path)
    : id_(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT))
  {
    if (id_ < 0) {
      throw FileError("pcms::fusion: could not open " + path);
    }
  }
  StoredFile(const StoredFile&) = delete;
  StoredFile& operator=(const StoredFile&) = delete;
  ~StoredFile() { H5Fclose(id_); }

  /// Whether the file has the object at `path` (e.g. "time_000/fields/psi").
  [[nodiscard]] bool Has(const std::string& path) const
  {
    for (size_t end = path.find('/');; end = path.find('/', end + 1)) {
      if (H5Lexists(id_, path.substr(0, end).c_str(), H5P_DEFAULT) <= 0) {
        return false;
      }
      if (end == std::string::npos) {
        return true;
      }
    }
  }

private:
  hid_t id_;
};

/// An M3D-C1 source evaluated natively, see CreateM3DC1NativeSource.
class M3DC1NativeSource final : public Source
{
public:
  M3DC1NativeSource(std::shared_ptr<FusionIOSource> source,
                    std::shared_ptr<Source> wrapped, const std::string& path)
    : source_(std::move(source)), wrapped_(std::move(wrapped))
  {
    if (!EvaluatesNatively(*source_)) {
      throw UnsupportedError(
        "pcms::fusion: native evaluation needs an M3D-C1 source "
        "with a 2D mesh");
    }
    m3dc1_ = &dynamic_cast<m3dc1_source&>(source_->Get());
    const m3dc1_mesh* mesh = source_->DomainMesh();
    domain_mesh_ = mesh;
    mesh_ = std::make_shared<M3DC1NativeMesh>(*mesh);
    // the wrapped source's system: its period is 1.x's FIO_PERIOD
    geometry_ = std::make_shared<M3DC1Geometry>(
      mesh_, wrapped_->GetGeometry()->GetCoordinateSystem());
    scalars_ =
      std::make_shared<M3DC1NativeSpace>(geometry_, mesh_->GetFrames(), 1);
    vectors_ =
      std::make_shared<M3DC1NativeSpace>(geometry_, mesh_->GetFrames(), 3);
    const StoredFile file(path);
    for (int q = 0; q <= static_cast<int>(Quantity::Velocity); ++q) {
      const auto quantity = static_cast<Quantity>(q);
      if (Available(quantity, file)) {
        quantities_.push_back({quantity, NumComponents(quantity)});
      }
    }
  }

  [[nodiscard]] std::shared_ptr<const Geometry> GetGeometry() const override
  {
    return geometry_;
  }

  /// The quantities with a definition (for a species) whose stored fields
  /// the file has, in a time slice where the definition reads them.
  [[nodiscard]] std::vector<QuantityInfo> Quantities() const override
  {
    return quantities_;
  }

  [[nodiscard]] std::vector<Real> Times() const override
  {
    return wrapped_->Times();
  }

  [[nodiscard]] std::optional<Box> BoundingBox() const override
  {
    return wrapped_->BoundingBox();
  }

  [[nodiscard]] std::optional<Real> EvaluateSeries(Series series,
                                                   Real time) const override
  {
    return wrapped_->EvaluateSeries(series, time);
  }

  [[nodiscard]] Function<Real> CreateFunction(
    Quantity quantity, const Options& options) const override
  {
    return FunctionOf(quantity, Build(quantity, options));
  }

  /// The weighted sum of the terms' quantities as one native quantity, whose
  /// fields are the sums of the terms' (the quantities are linear in them);
  /// their sources are ignored.
  [[nodiscard]] Function<Real> CreateSum(
    Quantity quantity, const std::vector<SumTerm>& terms) const
  {
    std::vector<ScaledField> slots[NumSlots];
    NativeQuantity sum;
    for (const auto& term : terms) {
      const NativeQuantity q = Build(quantity, term.options);
      const Real scale = term.weight * q.factor;
      for (int k = 0; k < NumSlots; ++k) {
        if (!q.fields[k].Empty()) {
          slots[k].push_back({q.fields[k], scale * q.linfac, q.phase});
        }
        if (!q.equilibria[k].Empty()) {
          slots[k].push_back({q.equilibria[k], scale, q.phase});
        }
      }
      sum.kind = q.kind;
      sum.fprime = q.fprime;
      sum.toroidal = q.toroidal;
      sum.offset += scale * q.offset;
      sum.log_term += scale * q.log_term;
    }
    for (int k = 0; k < NumSlots; ++k) {
      sum.fields[k] = SumFields(slots[k]);
    }
    return FunctionOf(quantity, std::move(sum));
  }

private:
  // The native quantity of `quantity` with `options`.
  NativeQuantity Build(Quantity quantity, const Options& options) const
  {
    if (options.species && !NeedsSpecies(quantity)) {
      throw InvalidOptionError("pcms::fusion: \"" +
                               std::string(Name(quantity)) +
                               "\" does not take the species option");
    }
    if (std::ranges::none_of(quantities_, [quantity](const auto& info) {
          return info.quantity == quantity;
        })) {
      if (source_->Provides(quantity) && !Defined(quantity)) {
        throw NotNative(quantity);
      }
      if (quantity == Quantity::VectorPotential && m3dc1_->ifprime != 0) {
        throw MissingDataError(
          "pcms::fusion: the native vector potential needs the stored field "
          "f, and this file stores fp (ifprime)");
      }
      std::vector<std::string> available;
      for (const auto& info : quantities_) {
        available.emplace_back(Name(info.quantity));
      }
      ThrowUnknownQuantity("pcms::fusion", Name(quantity), available);
    }
    const auto definition = Define(quantity, options.species);
    if (!definition) {
      throw NotNative(quantity);
    }
    const Definition& d = *definition;
    const ResolvedOptions resolved = Resolve(options, d.equilibrium_only);
    NativeQuantity q;
    q.kind = d.kind;
    for (int k = 0; k < NumSlots; ++k) {
      if (d.fields[k].empty() || (k == d.toroidal_slot && !resolved.use_f)) {
        continue;
      }
      q.fields[k] = Load(d.fields[k], resolved.time);
      if (resolved.eqsub && k != d.toroidal_slot) {
        q.equilibria[k] = Load(d.fields[k], -1);
      }
    }
    q.linfac = resolved.linfac;
    q.factor = d.factor;
    q.offset = d.offset;
    if (d.flux_norm) {
      std::tie(q.factor, q.offset) = FluxNorm(options);
    }
    q.phase = options.phase.value_or(0.);
    q.fprime = m3dc1_->ifprime != 0;
    q.toroidal = m3dc1_->itor == 1;
    if (d.kind == NativeKind::VectorPotential &&
        resolved.part != Part::Perturbed && q.toroidal) {
      q.log_term = m3dc1_->bzero * m3dc1_->rzero;
    }
    return q;
  }

  // `q` as a function of `quantity` on the scalar or vector space.
  Function<Real> FunctionOf(Quantity quantity, NativeQuantity q) const
  {
    if (q.kind != NativeKind::Scalar) {
      return vectors_->CreateFunction<Real>(
        Metadata(quantity),
        std::make_unique<NativeQuantityData>(
          std::move(q),
          QuantityBasis(quantity, geometry_->GetCoordinateSystem())));
    }
    return scalars_->CreateFunction<Real>(
      Metadata(quantity), std::make_unique<NativeQuantityData>(
                            std::move(q), QuantityBasis(quantity, nullptr)));
  }

  static UnsupportedError NotNative(Quantity quantity)
  {
    return UnsupportedError(
      "pcms::fusion: \"" + std::string(Name(quantity)) +
      "\" is not evaluated natively; open the source with "
      "Evaluation::FusionIO to evaluate it with Fusion-IO 1.x");
  }

  // The species of `quantity` to define it with: none, or each species.
  static std::vector<std::optional<Species>> SpeciesOf(Quantity quantity)
  {
    if (NeedsSpecies(quantity)) {
      return {Species::MainIon, Species::Electron};
    }
    return {std::nullopt};
  }

  // Whether `quantity` has a definition, for some species.
  bool Defined(Quantity quantity) const
  {
    return std::ranges::any_of(SpeciesOf(quantity), [&](const auto& species) {
      return Define(quantity, species).has_value();
    });
  }

  // Whether `quantity` has a definition, for some species, whose stored
  // fields `file` has: in the equilibrium, or in time slice 0 (with f where
  // 1.x takes it); the equilibrium only in the equilibrium where the file
  // subtracts it.
  bool Available(Quantity quantity, const StoredFile& file) const
  {
    const m3dc1_source& s = *m3dc1_;
    const bool use_f = s.i3d == 1 || s.icomplex == 1;
    const auto has = [&](const Definition& d, const std::string& slice,
                         bool with_f) {
      for (int k = 0; k < NumSlots; ++k) {
        if (k == d.toroidal_slot && !with_f) {
          continue;
        }
        for (const auto& term : d.fields[k]) {
          if (!file.Has(slice + "/fields/" + term.name)) {
            return false;
          }
        }
      }
      return true;
    };
    for (const auto& species : SpeciesOf(quantity)) {
      const auto d = Define(quantity, species);
      if (!d || (d->flux_norm && !(file.Has("scalars/psimin") &&
                                   file.Has("scalars/psi_lcfs")))) {
        continue;
      }
      if (has(*d, "equilibrium", false) ||
          (!(d->equilibrium_only && s.eqsubtract == 1) &&
           has(*d, "time_000", use_f))) {
        return true;
      }
    }
    return false;
  }

  // The definition of `quantity` for `species`, as m3dc1_source::get_field;
  // nullopt for what is not evaluated natively.
  // @throws if `quantity` needs a species and `species` is unset
  std::optional<Definition> Define(Quantity quantity,
                                   std::optional<Species> species) const
  {
    const m3dc1_source& s = *m3dc1_;
    if (NeedsSpecies(quantity) && !species) {
      throw InvalidOptionError("pcms::fusion: \"" +
                               std::string(Name(quantity)) +
                               "\" needs the species option");
    }
    const bool electron = species == Species::Electron;
    const auto scalar = [](std::string name, Real factor) {
      Definition d;
      d.fields[0] = {{std::move(name)}};
      d.factor = factor;
      return d;
    };
    switch (quantity) {
      case Quantity::PoloidalFlux:
        return scalar("psi", 2. * std::numbers::pi * s.B0 * s.L0 * s.L0);
      case Quantity::PoloidalFluxNorm: {
        Definition d = scalar("psi", 1.);
        d.flux_norm = true;
        return d;
      }
      case Quantity::TotalPressure: return scalar("P", s.p0);
      case Quantity::Pressure: {
        if (electron) {
          return scalar("Pe", s.p0);
        }
        // m3dc1_pi_field: the total less the electron pressure
        Definition d = scalar("P", s.p0);
        d.fields[0].push_back({"Pe", -1.});
        return d;
      }
      case Quantity::Density:
        if (electron && s.version < 23) {
          return scalar("den", s.n0 * s.z_ion);
        }
        return scalar(electron ? "ne" : "den", s.n0);
      case Quantity::Temperature:
        return scalar(electron ? "te" : "ti", s.temp0);
      case Quantity::Resistivity: {
        Definition d = scalar("eta", s.eta0);
        d.equilibrium_only = true;
        return d;
      }
      case Quantity::TotalRadiation: return scalar("kprad_rad", s.p0 / s.t0);
      case Quantity::BootstrapCurrent: return scalar("JpdotB", s.J0);
      case Quantity::BootstrapCurrentDnDpsi:
        return scalar("JpdotB_dndpsi", s.J0);
      case Quantity::BootstrapCurrentDteDpsi:
        return scalar("JpdotB_dtedpsi", s.J0);
      case Quantity::BootstrapCurrentDtiDpsi:
        return scalar("JpdotB_dtidpsi", s.J0);
      case Quantity::BootstrapCurrentL31: return scalar("Jbs_L31", 1.);
      case Quantity::BootstrapCurrentL32: return scalar("Jbs_L32", 1.);
      case Quantity::BootstrapCurrentL34: return scalar("Jbs_L34", 1.);
      case Quantity::BootstrapCurrentAlpha: return scalar("Jbs_alpha", 1.);
      case Quantity::MagneticField:
      case Quantity::CurrentDensity: {
        Definition d;
        d.kind = quantity == Quantity::MagneticField
                   ? NativeKind::MagneticField
                   : NativeKind::CurrentDensity;
        d.fields[0] = {{"psi"}};
        d.fields[1] = {{"I"}};
        d.fields[2] = {{s.ifprime != 0 ? "fp" : "f"}};
        d.toroidal_slot = 2;
        d.factor = quantity == Quantity::MagneticField ? s.B0 : s.J0;
        return d;
      }
      case Quantity::VectorPotential: {
        Definition d;
        d.kind = NativeKind::VectorPotential;
        d.fields[0] = {{"psi"}};
        d.fields[2] = {{"f"}};
        d.toroidal_slot = 2;
        d.factor = s.B0 * s.L0;
        return d;
      }
      case Quantity::ElectricField: {
        Definition d;
        d.kind = NativeKind::ElectricField;
        d.fields[0] = {{"E_R"}};
        d.fields[1] = {{"E_PHI"}};
        d.fields[2] = {{"E_Z"}};
        d.factor = s.Phi0 / s.L0;
        return d;
      }
      case Quantity::FluidVelocity: {
        Definition d;
        d.kind = NativeKind::FluidVelocity;
        d.fields[0] = {{"phi"}};
        d.fields[1] = {{"V"}};
        d.fields[2] = {{"chi"}};
        d.factor = s.v0;
        return d;
      }
      default: break;
    }
    return std::nullopt;
  }

  // The normalized flux's factor and offset: (psi - psi_axis) / (psi_lcfs -
  // psi_axis) at the time of the requested slice, without the offset for the
  // perturbed part.
  std::pair<Real, Real> FluxNorm(const Options& options) const
  {
    fio_source& s = source_->Get();
    const int timeslice = options.timeslice.value_or(0);
    const auto slice_time = source_->SliceTime(timeslice);
    if (!slice_time) {
      throw MissingDataError("pcms::fusion: no time slice " +
                             std::to_string(timeslice));
    }
    const Real time = *slice_time;
    const auto series = [&](series_type type) {
      fio_series* opened = nullptr;
      const int status = s.get_series(type, &opened);
      const std::unique_ptr<fio_series> owned(opened);
      Real value = 0.;
      if (status != FIO_SUCCESS || owned->eval(time, &value) != FIO_SUCCESS) {
        throw MissingDataError(
          "pcms::fusion: could not evaluate the flux series of "
          "the normalized flux");
      }
      return value;
    };
    const Real axis = series(FIO_MAGAXIS_PSI);
    const Real lcfs = series(FIO_LCFS_PSI);
    const bool perturbed = options.part == Part::Perturbed;
    return {1. / (lcfs - axis), perturbed ? 0. : axis};
  }

  // m3dc1_fio_field::load's resolution of the time slice, linear scale and
  // equilibrium subtraction.
  ResolvedOptions Resolve(const Options& options, bool equilibrium_only) const
  {
    const m3dc1_source& s = *m3dc1_;
    if (s.extsubtract == 1 && s.version < 8) {
      throw UnsupportedError(
        "pcms::fusion: native evaluation of files with subtracted "
        "external fields is not supported; open the source with "
        "Evaluation::FusionIO");
    }
    ResolvedOptions resolved;
    resolved.time = options.timeslice.value_or(0);
    resolved.linfac = options.linear_scale.value_or(1.);
    resolved.part =
      equilibrium_only ? Part::Equilibrium : options.part.value_or(Part::Total);
    if (resolved.part == Part::Equilibrium && s.eqsubtract == 1) {
      resolved.time = -1;
    }
    resolved.eqsub = s.eqsubtract == 1 && resolved.part != Part::Perturbed;
    resolved.use_f = s.i3d == 1 || s.icomplex == 1;
    if (resolved.time == -1) {
      resolved.eqsub = false;
      resolved.use_f = false;
    }
    if (resolved.linfac != 1. && (s.linear == 0 || resolved.time == -1)) {
      resolved.linfac = 1.;
    }
    return resolved;
  }

  // A slot's stored fields of time slice `time`, summed.
  NativeField Load(const std::vector<StoredTerm>& terms, int time) const
  {
    if (terms.size() == 1 && terms.front().weight == 1.) {
      return Load(terms.front().name, time);
    }
    std::vector<ScaledField> scaled;
    for (const auto& term : terms) {
      scaled.push_back({Load(term.name, time), term.weight});
    }
    return SumFields(scaled);
  }

  // The coefficients of a stored field on the device, read once.
  NativeField Load(const std::string& name, int time) const
  {
    auto& loaded = fields_[{name, time}];
    if (!loaded.Empty()) {
      return loaded;
    }
    m3dc1_field* field = m3dc1_->file.load_field(name.c_str(), time);
    if (field == nullptr) {
      throw MissingDataError(
        "pcms::fusion: could not read the M3D-C1 field \"" + name +
        "\" of time slice " + std::to_string(time));
    }
    // 2D fields: real ones and complex ones (a toroidal mode); not 3D,
    // stellarator or compound fields
    const auto* complex = dynamic_cast<const m3dc1_complex_field*>(field);
    if (typeid(*field) != typeid(m3dc1_field) &&
        typeid(*field) != typeid(m3dc1_complex_field)) {
      throw UnsupportedError("pcms::fusion: the M3D-C1 field \"" + name +
                             "\" of time slice " + std::to_string(time) +
                             " is not a 2D field; only those are evaluated "
                             "natively (open the source with "
                             "Evaluation::FusionIO)");
    }
    if (field->mesh != domain_mesh_ &&
        !SameElements(*field->mesh, *domain_mesh_)) {
      throw UnsupportedError("pcms::fusion: the M3D-C1 field \"" + name +
                             "\" of time slice " + std::to_string(time) +
                             " is on another mesh");
    }
    loaded.real = Upload(field->data, name);
    // A complex field of toroidal mode 0 evaluates to its real part
    // (m3dc1_complex_field::eval: cos(0) = 1, sin(0) = 0).
    if (complex != nullptr && complex->ntor != 0) {
      loaded.imag = Upload(complex->data_i, name + "_i");
      loaded.kphi = 2. * std::numbers::pi * static_cast<Real>(complex->ntor) /
                    field->mesh->period;
    }
    return loaded;
  }

  // nelms x 20 coefficients copied to the device
  Coefficients Upload(const double* data, const std::string& name) const
  {
    const Kokkos::View<const Real**, Kokkos::LayoutRight, HostMemorySpace,
                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      host(data, static_cast<size_t>(mesh_->NumElements()), NumBasis);
    Kokkos::View<Real**, Kokkos::LayoutRight, DeviceMemorySpace> device(
      Kokkos::view_alloc(Kokkos::WithoutInitializing,
                         "m3dc1_coefficients_" + name),
      host.extent(0), NumBasis);
    Kokkos::deep_copy(device, host);
    return device;
  }

  std::shared_ptr<FusionIOSource> source_;
  std::shared_ptr<Source> wrapped_;
  m3dc1_source* m3dc1_ = nullptr;
  const m3dc1_mesh* domain_mesh_ = nullptr;
  std::shared_ptr<const M3DC1NativeMesh> mesh_;
  std::shared_ptr<const M3DC1Geometry> geometry_;
  std::shared_ptr<const FunctionSpace> scalars_;
  std::shared_ptr<const FunctionSpace> vectors_;
  mutable std::map<std::pair<std::string, int>, NativeField> fields_;
  std::vector<QuantityInfo> quantities_;
};

} // namespace

M3DC1NativeMesh::M3DC1NativeMesh(const m3dc1_mesh& mesh)
  : period_(mesh.period), tolerance_(NativeSearchTolerance(mesh))
{
  std::tie(triangles_, candidates_) = BinTriangles(mesh, tolerance_);
  const auto n = static_cast<size_t>(mesh.nelms);
  Kokkos::View<Real**, Kokkos::LayoutRight, DeviceMemorySpace> frames(
    Kokkos::view_alloc(Kokkos::WithoutInitializing, "m3dc1_frames"), n,
    NumFrameColumns);
  const auto host = Kokkos::create_mirror_view(frames);
  for (size_t e = 0; e < n; ++e) {
    host(e, FrameX) = mesh.x[e];
    host(e, FrameZ) = mesh.z[e];
    host(e, FrameCo) = mesh.co[e];
    host(e, FrameSn) = mesh.sn[e];
    host(e, FrameB) = mesh.b[e];
  }
  Kokkos::deep_copy(frames, host);
  frames_ = frames;
}

bool EvaluatesNatively(const FusionIOSource& source)
{
  const auto* m3dc1 = dynamic_cast<const m3dc1_source*>(&source.Get());
  return m3dc1 != nullptr && m3dc1->i3d != 1 && source.DomainMesh() != nullptr;
}

std::shared_ptr<Source> CreateM3DC1NativeSource(
  std::shared_ptr<FusionIOSource> source, std::shared_ptr<Source> wrapped,
  const std::string& path)
{
  return std::make_shared<M3DC1NativeSource>(std::move(source),
                                             std::move(wrapped), path);
}

std::optional<Function<Real>> CreateM3DC1NativeSum(
  Quantity quantity, const std::vector<SumTerm>& terms)
{
  const auto* native =
    dynamic_cast<const M3DC1NativeSource*>(terms.front().source.get());
  if (native == nullptr) {
    return std::nullopt;
  }
  return native->CreateSum(quantity, terms);
}

} // namespace pcms::fusion::detail
