// Fsv_Run: OpenROAD's field solver (fsv) on its own, without Bazel, OpenDB or Tcl -- to solve the same geometry as
// FastCap2 on the stack OpenROAD's pex uses.  Build (from an OpenROAD clone; the solver core needs only C++20):
//
//   F=~/OpenROAD/openroad/fsv
//   g++ -O2 -std=c++20 -I$F/include -I$F/src -o fsv_run Fsv_Run.cpp $F/src/{Scene,Solver,WorkerPool,Geometry,\
//       AliasTable,CubeGreens,CubePanels,Dielectric,GaussianSurface,LayerModes,LayeredCubeGreens,\
//       LayeredSquareGreens,SpatialIndex,SquareGreens,Itf,Stack}.cpp -lpthread
//
// Run:   ./fsv_run sky130.itf geometry.txt [tol 0.003] [threads 2]
// Geometry file (um; z = 0 is the ground plane, as fsv places the ITF layers -- Itf_To_Stack.py gives the heights):
//   net <name> [ground]          then its boxes:
//   box x1 y1 z1 x2 y2 z2
//   window x1 y1 x2 y2           (optional) the solve region in x / y
//   solve <name>                 (optional, repeatable) solve only these nets' rows; default: every net not grounded
//   2d                           (first line) a cross-section instead: "rect x1 z1 x2 z2", per-um answers
// Output: one line per net that is not grounded: total, its standard error, ground, couplings to each other net, in
// fF (fF/um in 2d).  Coatings (ITF IS_CONFORMAL) go around every box whose z extent is a coated layer's.
#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>

#include "fsv/Itf.h"
#include "fsv/Scene.h"
#include "fsv/Solver.h"

using namespace fsv;

int main(int argc, char** argv)
{
  if (argc < 3) {
    std::cerr << "usage: fsv_run <itf> <geometry> [tol] [threads]\n";
    return 1;
  }
  Stack stack = readItfFile(argv[1]);
  const double tol = argc > 3 ? atof(argv[3]) : 0.003;
  const int threads = argc > 4 ? atoi(argv[4]) : 2;
  std::ifstream in(argv[2]);
  std::string line;
  bool two = false;
  Geometry g3;
  Geometry2D g2;
  int cur = -1;
  std::vector<bool> grounded;
  std::vector<std::string> only;
  while (std::getline(in, line)) {
    std::istringstream s(line);
    std::string k;
    if (!(s >> k)) {
      continue;
    }
    if (k == "2d") {
      two = true;
    } else if (k == "net") {
      std::string n, f;
      s >> n >> f;
      cur = two ? g2.addNet(n) : g3.addNet(n);
      grounded.push_back(f == "ground");
      if (!two && f == "ground") {
        g3.setGrounded(cur);
      }
    } else if (k == "box") {
      Box b;
      s >> b.lo[0] >> b.lo[1] >> b.lo[2] >> b.hi[0] >> b.hi[1] >> b.hi[2];
      g3.addBox(cur, b);
    } else if (k == "rect") {
      Rect r;
      s >> r.lo[0] >> r.lo[1] >> r.hi[0] >> r.hi[1];
      g2.addRect(cur, r);
    } else if (k == "solve") {
      std::string n;
      s >> n;
      only.push_back(n);
    } else if (k == "window") {
      AlignedBox<2> w;
      s >> w.lo[0] >> w.lo[1] >> w.hi[0] >> w.hi[1];
      g3.setWindow(w);
    }
  }
  SolverOptions so;
  so.threads = threads;
  Solver solver(so);
  SolveOptions o;
  o.tol_total = tol;
  o.tol_coupling = tol * 3;
  const int n = two ? g2.netCount() : g3.netCount();
  std::unique_ptr<Scene> s3;
  std::unique_ptr<Scene2D> s2;
  if (two) {
    s2 = std::make_unique<Scene2D>(g2, stack);
  } else {
    s3 = std::make_unique<Scene>(g3, stack);
  }
  for (int m = 0; m < n; m++) {
    if (grounded[m]) {
      continue;
    }
    const std::string& name = two ? g2.netName(m) : g3.netName(m);
    if (!only.empty() && std::find(only.begin(), only.end(), name) == only.end()) {
      continue;
    }
    const CapRow r = two ? solver.solve(*s2, m, o) : solver.solve(*s3, m, o);
    std::cout << "ROW " << (two ? g2.netName(m) : g3.netName(m)) << " total " << r.total() << " sigma "
              << r.sigma[m] << " ground " << -r.ground;
    for (int j = 0; j < n; j++) {
      if (j != m) {
        std::cout << " C(" << (two ? g2.netName(j) : g3.netName(j)) << ") " << r.coupling(j);
      }
    }
    std::cout << " walks " << r.walks << "\n";
  }
}