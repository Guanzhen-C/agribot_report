// Static FCL probe for exact orchard/tool collision geometry. No robot interfaces.
#include <fcl/geometry/bvh/BVH_model.h>
#include <fcl/geometry/shape/box.h>
#include <fcl/geometry/shape/sphere.h>
#include <fcl/math/bv/OBBRSS.h>
#include <fcl/narrowphase/collision.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace {
using Geometry = std::shared_ptr<fcl::CollisionGeometryd>;

fcl::Transform3d pose(const double* row) {
  fcl::Transform3d result = fcl::Transform3d::Identity();
  if (!row) return result;
  for (int i = 0; i < 3; ++i) {
    result.translation()(i) = row[i];
    for (int j = 0; j < 3; ++j) result.linear()(i, j) = row[3 + 3*i + j];
  }
  return result;
}
}  // namespace

extern "C" {

void* orchard_mesh(const double* vertices, std::size_t n,
                   const std::int32_t* triangles, std::size_t m) noexcept {
  if (!n || !m || n > std::numeric_limits<int>::max() || m > std::numeric_limits<int>::max()) return nullptr;
  try {
    auto mesh = std::make_shared<fcl::BVHModel<fcl::OBBRSSd>>();
    std::vector<fcl::Vector3d> points;
    std::vector<fcl::Triangle> faces;
    points.reserve(n);
    faces.reserve(m);
    for (std::size_t i = 0; i < n; ++i)
      points.emplace_back(vertices[3*i], vertices[3*i+1], vertices[3*i+2]);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t k = 0; k < 3; ++k)
        if (triangles[3*i+k] < 0 || static_cast<std::size_t>(triangles[3*i+k]) >= n) return nullptr;
      faces.emplace_back(triangles[3*i], triangles[3*i+1], triangles[3*i+2]);
    }
    if (mesh->beginModel(static_cast<int>(m), static_cast<int>(n)) != fcl::BVH_OK ||
        mesh->addSubModel(points, faces) != fcl::BVH_OK || mesh->endModel() != fcl::BVH_OK)
      return nullptr;
    mesh->computeLocalAABB();
    return new Geometry(std::move(mesh));
  } catch (...) {
    return nullptr;
  }
}

void* orchard_box(double x, double y, double z) noexcept {
  try { return new Geometry(std::make_shared<fcl::Boxd>(x, y, z)); }
  catch (...) { return nullptr; }
}

void* orchard_sphere(double radius) noexcept {
  try { return new Geometry(std::make_shared<fcl::Sphered>(radius)); }
  catch (...) { return nullptr; }
}

void orchard_release(void* pointer) noexcept { delete static_cast<Geometry*>(pointer); }

int orchard_intersections(const void* world, const double* fixed,
                          const void* moving, const double* poses,
                          std::size_t n, std::uint8_t* hits) noexcept {
  if (!world || !moving || !poses || !hits) return 0;
  try {
    const auto& a = *static_cast<const Geometry*>(world);
    const auto& b = *static_cast<const Geometry*>(moving);
    const auto anchored = pose(fixed);
    const fcl::CollisionRequestd request(1, false);
    for (std::size_t i = 0; i < n; ++i) {
      fcl::CollisionResultd result;
      fcl::collide(a.get(), anchored, b.get(), pose(poses+12*i), request, result);
      hits[i] = result.isCollision() ? 1 : 0;
    }
    return 1;
  } catch (...) {
    return 0;
  }
}
}  // extern "C"
