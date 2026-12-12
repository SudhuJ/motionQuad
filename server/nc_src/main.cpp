// NeurCross quad extraction: libigl MIQ (global seamless parametrization aligned
// to a per-face cross field) followed by libQEx quad extraction.
//
// Usage:
//   neurcross_extract <tri_mesh> <crossfield.txt> <out_quad.obj> <target_quads>
//                     [stiffness=5] [iter=5] [max_tries=4] [tol=0.15]
//   If <target_quads> is negative, its absolute value is used directly as the
//   MIQ gradientSize (no auto-tuning).
//
// crossfield.txt: one row per face, 6 floats: alpha_xyz beta_xyz (NeurCross output).

#include <igl/read_triangle_mesh.h>
#include <igl/doublearea.h>
#include <igl/per_face_normals.h>
#include <igl/copyleft/comiso/miq.h>

#include <OpenMesh/Core/IO/MeshIO.hh>
#include <qex.h>

#include <Eigen/Core>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static bool load_crossfield(const std::string &path, int nF, Eigen::MatrixXd &A, Eigen::MatrixXd &B) {
  std::ifstream is(path);
  if (!is) return false;
  A.resize(nF, 3);
  B.resize(nF, 3);
  std::string line;
  int r = 0;
  while (std::getline(is, line) && r < nF) {
    if (line.empty()) continue;
    std::istringstream ls(line);
    double v[6];
    for (int k = 0; k < 6; ++k) ls >> v[k];
    A.row(r) << v[0], v[1], v[2];
    B.row(r) << v[3], v[4], v[5];
    ++r;
  }
  return r == nF;
}

struct Result {
  int quads = 0;
  int nonquads = 0;
  int verts = 0;
  QEx::QuadMesh mesh;
};

static void run_once(const Eigen::MatrixXd &V, const Eigen::MatrixXi &F, const Eigen::MatrixXd &PD1,
                     const Eigen::MatrixXd &PD2, double gs, double stiffness, int iter, Result &res,
                     double &miq_sec, double &qex_sec) {
  Eigen::MatrixXd UV;
  Eigen::MatrixXi FUV;
  auto t0 = std::chrono::steady_clock::now();
  igl::copyleft::comiso::miq(V, F, PD1, PD2, UV, FUV, gs, stiffness, /*directRound*/ false, iter,
                             /*localIter*/ 5, /*doRound*/ true, /*singularityRound*/ true);
  auto t1 = std::chrono::steady_clock::now();
  miq_sec = std::chrono::duration<double>(t1 - t0).count();

  QEx::TriMesh tm;
  std::vector<QEx::TriMesh::VertexHandle> vh(V.rows());
  for (int i = 0; i < V.rows(); ++i) vh[i] = tm.add_vertex(QEx::TriMesh::Point(V(i, 0), V(i, 1), V(i, 2)));
  std::vector<QEx::TriMesh::FaceHandle> fh(F.rows());
  int failed = 0;
  for (int f = 0; f < F.rows(); ++f) {
    fh[f] = tm.add_face(vh[F(f, 0)], vh[F(f, 1)], vh[F(f, 2)]);
    if (!fh[f].is_valid()) ++failed;
  }
  if (failed) std::cerr << "WARNING: " << failed << " faces could not be added to OpenMesh (non-manifold)\n";
  std::vector<OpenMesh::Vec2d> uvs(tm.n_halfedges(), OpenMesh::Vec2d(0, 0));
  for (int f = 0; f < F.rows(); ++f) {
    if (!fh[f].is_valid()) continue;
    for (auto h : tm.fh_range(fh[f])) {
      int v = tm.to_vertex_handle(h).idx();
      int c = -1;
      for (int k = 0; k < 3; ++k)
        if (F(f, k) == v) c = k;
      uvs[h.idx()] = OpenMesh::Vec2d(UV(FUV(f, c), 0), UV(FUV(f, c), 1));
    }
  }
  res.mesh.clear();
  QEx::extractQuadMeshOM(&tm, &uvs, nullptr, &res.mesh);
  auto t2 = std::chrono::steady_clock::now();
  qex_sec = std::chrono::duration<double>(t2 - t1).count();
  res.quads = res.nonquads = 0;
  for (auto f : res.mesh.faces()) {
    if (res.mesh.valence(f) == 4) ++res.quads;
    else ++res.nonquads;
  }
  res.verts = res.mesh.n_vertices();
}

int main(int argc, char **argv) {
  if (argc < 5) {
    std::cerr << "usage: " << argv[0]
              << " <tri_mesh> <crossfield.txt> <out.obj> <target_quads|-gradientSize> [stiffness=5] [iter=5] "
                 "[max_tries=4] [tol=0.15]\n";
    return 1;
  }
  std::string mesh_path = argv[1], cf_path = argv[2], out_path = argv[3];
  double target = std::atof(argv[4]);
  double stiffness = argc > 5 ? std::atof(argv[5]) : 5.0;
  int iter = argc > 6 ? std::atoi(argv[6]) : 5;
  int max_tries = argc > 7 ? std::atoi(argv[7]) : 4;
  double tol = argc > 8 ? std::atof(argv[8]) : 0.15;

  Eigen::MatrixXd V;
  Eigen::MatrixXi F;
  if (!igl::read_triangle_mesh(mesh_path, V, F)) {
    std::cerr << "cannot read mesh\n";
    return 2;
  }
  Eigen::MatrixXd A, B;
  if (!load_crossfield(cf_path, F.rows(), A, B)) {
    std::cerr << "cannot read cross field (need " << F.rows() << " rows)\n";
    return 3;
  }
  // project onto face tangent planes and normalise (NeurCross vectors are already tangent)
  Eigen::MatrixXd N;
  igl::per_face_normals(V, F, N);
  for (int f = 0; f < F.rows(); ++f) {
    Eigen::RowVector3d n = N.row(f);
    Eigen::RowVector3d a = A.row(f) - A.row(f).dot(n) * n;
    a.normalize();
    Eigen::RowVector3d b = n.cross(a);  // exactly orthogonal second direction (consistent orientation)
    if (b.dot(B.row(f)) < 0) b = -b;
    A.row(f) = a;
    B.row(f) = b;
  }

  Eigen::VectorXd dblA;
  igl::doublearea(V, F, dblA);
  double area = 0.5 * dblA.sum();
  double diag = (V.colwise().maxCoeff() - V.colwise().minCoeff()).norm();

  double gs;
  bool tune = target > 0;
  if (tune) gs = diag * std::sqrt(target / area);  // libigl divides gradientSize by bbox diagonal
  else gs = -target;

  Result best;
  double best_err = 1e30, best_gs = gs;
  int tries = tune ? max_tries : 1;
  double total_miq = 0, total_qex = 0;
  for (int t = 0; t < tries; ++t) {
    Result r;
    double ms, qs;
    run_once(V, F, A, B, gs, stiffness, iter, r, ms, qs);
    total_miq += ms;
    total_qex += qs;
    double err = tune ? std::fabs(double(r.quads) / target - 1.0) : 0.0;
    std::cout << "try " << t << " gradientSize=" << gs << " quads=" << r.quads << " nonquads=" << r.nonquads
              << " verts=" << r.verts << " miq_s=" << ms << " qex_s=" << qs << std::endl;
    if (r.quads > 0 && (r.nonquads < best.nonquads || best.quads == 0 ||
                        (r.nonquads == best.nonquads && err < best_err))) {
      best_err = err;
      best_gs = gs;
      best.quads = r.quads;
      best.nonquads = r.nonquads;
      best.verts = r.verts;
      best.mesh = r.mesh;
    }
    if (!tune || (err <= tol && r.nonquads == 0)) break;
    if (r.quads > 0) gs *= std::sqrt(target / double(r.quads));
    else gs *= 1.1;  // perturb
  }
  if (best.quads == 0) {
    std::cerr << "FAILED: no quads extracted\n";
    return 4;
  }
  // write OBJ manually (pure polygon output, full precision)
  std::ofstream os(out_path);
  os.precision(12);
  for (auto v : best.mesh.vertices()) {
    auto p = best.mesh.point(v);
    os << "v " << p[0] << " " << p[1] << " " << p[2] << "\n";
  }
  for (auto f : best.mesh.faces()) {
    os << "f";
    for (auto v : best.mesh.fv_range(f)) os << " " << v.idx() + 1;
    os << "\n";
  }
  os.close();
  std::cout << "RESULT gradientSize=" << best_gs << " quads=" << best.quads << " nonquads=" << best.nonquads
            << " verts=" << best.verts << " miq_total_s=" << total_miq << " qex_total_s=" << total_qex
            << std::endl;
  return 0;
}
