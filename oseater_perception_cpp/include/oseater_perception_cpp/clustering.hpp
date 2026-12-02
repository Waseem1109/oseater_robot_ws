// Lidar person-candidate extraction with no ROS dependency.
// Same steps and thresholds as oseater_perception/core.py.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace oseater
{

struct Point3
{
  float x, y, z;
};

struct Params
{
  double sensor_height = 0.376, ground_margin = 0.08, max_range = 8.0, half_fov_deg = 82.0;
  double max_height = 2.3, voxel = 0.05, radius = 0.25;
  int min_points = 20;
  double min_width = 0.08, max_width = 1.2, min_top = 0.35, max_top = 2.2, max_bottom = 0.8;
};

struct Candidate
{
  std::array<double, 3> centre, box_centre, size;
  int points;
};

// Keep non-ground points ahead of the robot (flat ground assumed).
inline bool keep_point(const Point3 & p, const Params & c)
{
  if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {return false;}
  const double height = p.z + c.sensor_height;
  return std::hypot(p.x, p.y) < c.max_range &&
         std::abs(std::atan2(p.y, p.x)) < c.half_fov_deg * M_PI / 180.0 &&
         height > c.ground_margin && height < c.max_height;
}

// 21 bits per axis: unique for any cell index within about +/- one million.
inline std::uint64_t cell_key(std::int64_t i, std::int64_t j, std::int64_t k)
{
  const std::int64_t off = 1 << 20;
  return (static_cast<std::uint64_t>(i + off) << 42) |
         (static_cast<std::uint64_t>(j + off) << 21) | static_cast<std::uint64_t>(k + off);
}

class UnionFind
{
public:
  explicit UnionFind(std::size_t n)
  : parent_(n) {std::iota(parent_.begin(), parent_.end(), 0);}
  int find(int a)
  {
    while (parent_[a] != a) {a = parent_[a] = parent_[parent_[a]];}
    return a;
  }
  void join(int a, int b) {parent_[find(a)] = find(b);}

private:
  std::vector<int> parent_;
};

// `points` must already be filtered with keep_point().
inline std::vector<Candidate> person_candidates(
  const std::vector<Point3> & points, const Params & c)
{
  // 1. voxel downsample, keeping the number of raw points per voxel
  struct Voxel {double x = 0, y = 0, z = 0; int n = 0;};
  std::unordered_map<std::uint64_t, int> index;
  std::vector<Voxel> voxels;
  index.reserve(points.size());
  for (const auto & p : points) {
    const auto key = cell_key(
      std::floor(p.x / c.voxel), std::floor(p.y / c.voxel), std::floor(p.z / c.voxel));
    const auto [it, added] = index.emplace(key, static_cast<int>(voxels.size()));
    if (added) {voxels.emplace_back();}
    auto & v = voxels[it->second];
    v.x += p.x; v.y += p.y; v.z += p.z; ++v.n;
  }
  for (auto & v : voxels) {v.x /= v.n; v.y /= v.n; v.z /= v.n;}

  // 2. Euclidean clustering: a grid of cell size `radius` limits the search to 27 cells
  const int n = static_cast<int>(voxels.size());
  std::vector<std::array<std::int64_t, 3>> cell(n);
  std::unordered_map<std::uint64_t, std::vector<int>> grid;
  grid.reserve(n);
  for (int a = 0; a < n; ++a) {
    cell[a] = {static_cast<std::int64_t>(std::floor(voxels[a].x / c.radius)),
      static_cast<std::int64_t>(std::floor(voxels[a].y / c.radius)),
      static_cast<std::int64_t>(std::floor(voxels[a].z / c.radius))};
    grid[cell_key(cell[a][0], cell[a][1], cell[a][2])].push_back(a);
  }
  UnionFind sets(n);
  const double r2 = c.radius * c.radius;
  for (int a = 0; a < n; ++a) {
    for (int di = -1; di <= 1; ++di) {
      for (int dj = -1; dj <= 1; ++dj) {
        for (int dk = -1; dk <= 1; ++dk) {
          const auto it = grid.find(cell_key(cell[a][0] + di, cell[a][1] + dj, cell[a][2] + dk));
          if (it == grid.end()) {continue;}
          for (const int b : it->second) {
            if (b <= a) {continue;}
            const double dx = voxels[a].x - voxels[b].x, dy = voxels[a].y - voxels[b].y,
              dz = voxels[a].z - voxels[b].z;
            if (dx * dx + dy * dy + dz * dz <= r2) {sets.join(a, b);}
          }
        }
      }
    }
  }

  // 3. per-cluster bounds and weighted centre, then the size gate
  struct Stats
  {
    std::array<double, 3> lo{1e9, 1e9, 1e9}, hi{-1e9, -1e9, -1e9}, sum{0, 0, 0};
    int points = 0;
  };
  std::vector<Stats> stats(n);
  std::vector<int> roots;
  for (int a = 0; a < n; ++a) {
    const int root = sets.find(a);
    auto & s = stats[root];
    if (s.points == 0) {roots.push_back(root);}
    const std::array<double, 3> v{voxels[a].x, voxels[a].y, voxels[a].z};
    for (int d = 0; d < 3; ++d) {
      s.lo[d] = std::min(s.lo[d], v[d]);
      s.hi[d] = std::max(s.hi[d], v[d]);
      s.sum[d] += v[d] * voxels[a].n;
    }
    s.points += voxels[a].n;
  }
  std::vector<Candidate> out;
  for (const int root : roots) {
    const auto & s = stats[root];
    if (s.points < c.min_points) {continue;}
    Candidate k;
    for (int d = 0; d < 3; ++d) {
      k.size[d] = s.hi[d] - s.lo[d];
      k.box_centre[d] = (s.hi[d] + s.lo[d]) / 2;
      k.centre[d] = s.sum[d] / s.points;
    }
    k.points = s.points;
    const double footprint = std::max(k.size[0], k.size[1]);
    const double top = s.hi[2] + c.sensor_height, bottom = s.lo[2] + c.sensor_height;
    if (footprint >= c.min_width && footprint <= c.max_width && top >= c.min_top &&
      top <= c.max_top && bottom <= c.max_bottom)
    {
      out.push_back(k);
    }
  }
  return out;
}

}  // namespace oseater
