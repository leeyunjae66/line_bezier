#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ROS2 PathGenerator (2-click → segment → random cubic Bezier init):
- /clicked_point (geometry_msgs/PointStamped) : 2개 클릭 → 선분 형성
- 선분 기준 초기 3차 베지어 랜덤 샘플링 (t1=0.3, t2=0.6, offset=|segment|/10)
- /map (nav_msgs/OccupancyGrid) → 원형 장애물 세트 구축
- De Casteljau 분할 + AABB 프루닝으로 충돌 구간 탐색
- 내부 제어점(P1,P2) 외측으로 밀어 보정
- /path (nav_msgs/Path) 발행
"""

import math
from dataclasses import dataclass
from typing import List, Tuple, Sequence
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

import numpy as np
import rclpy as rp
from geometry_msgs.msg import PoseStamped, PointStamped
from nav_msgs.msg import Path, OccupancyGrid
from rclpy.node import Node

# ------------------------------
# 타입 별칭
# ------------------------------
Point = Tuple[float, float]


# ------------------------------
# 베지어/기하 유틸
# ------------------------------
def lerp2(p: Point, q: Point, t: float) -> Point:
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


def de_casteljau_split(ctrl: Sequence[Point], t: float):
    """임의 차수 베지어 분할: 왼쪽/오른쪽 제어점 반환"""
    work = [list(ctrl)]
    n = len(ctrl) - 1
    for _ in range(1, n + 1):
        prev = work[-1]
        cur = [lerp2(prev[i], prev[i + 1], t) for i in range(len(prev) - 1)]
        work.append(cur)
    left = [work[i][0] for i in range(n + 1)]
    right = [work[n - i][i] for i in range(n + 1)]
    return left, right


def bezier_eval(ctrl: Sequence[Point], t: float) -> Point:
    """디카스텔쥬로 점 평가"""
    pts = list(ctrl)
    n = len(pts) - 1
    for _ in range(1, n + 1):
        pts = [lerp2(pts[i], pts[i + 1], t) for i in range(len(pts) - 1)]
    return pts[0]


def bezier_flatness(ctrl: Sequence[Point]) -> float:
    """끝점 직선 대비 내부 CP 최대 편차(평탄성)"""
    p0, pn = ctrl[0], ctrl[-1]
    x0, y0 = p0
    x1, y1 = pn
    dx, dy = x1 - x0, y1 - y0
    denom = math.hypot(dx, dy)
    if denom == 0.0:
        return 0.0
    mx = 0.0
    for p in ctrl[1:-1]:
        num = abs(dy * (p[0] - x0) - dx * (p[1] - y0))
        d = num / denom
        mx = max(mx, d)
    return mx


def aabb_of_points(pts: Sequence[Point]):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def aabb_overlap(a, b) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)


def segment_circle_intersect(a: Point, b: Point, center: Point, r: float) -> bool:
    (x1, y1), (x2, y2) = a, b
    (cx, cy) = center
    dx, dy = x2 - x1, y2 - y1
    if dx == 0.0 and dy == 0.0:
        return math.hypot(cx - x1, cy - y1) <= r + 1e-12
    t = ((cx - x1) * dx + (cy - y1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    px, py = x1 + t * dx, y1 + t * dy
    return math.hypot(px - cx, py - cy) <= r + 1e-12


@dataclass
class Obstacle:
    circle: Tuple[Point, float]  # (center, radius)

    def aabb(self):
        (c, r) = self.circle
        (cx, cy) = c
        return (cx - r, cy - r, cx + r, cy + r)

    def aabb_overlap(self, aabb) -> bool:
        return aabb_overlap(self.aabb(), aabb)

    def seg_hit(self, a: Point, b: Point) -> bool:
        (c, r) = self.circle
        return segment_circle_intersect(a, b, c, r)


def find_intervals_bezier_hits(
    ctrl: Sequence[Point],
    obstacles: List[Obstacle],
    t0: float = 0.0,
    t1: float = 1.0,
    flat_eps: float = 1e-2,
    max_depth: int = 28,
):
    """디카스텔쥬 분할 + AABB 프루닝으로 충돌 의심 t-구간 찾기"""
    hits = []

    def rec(ctrl_local, a, b, depth):
        aabb = aabb_of_points(ctrl_local)
        if not any(obs.aabb_overlap(aabb) for obs in obstacles):
            return
        if (depth >= max_depth) or (bezier_flatness(ctrl_local) <= flat_eps):
            p0, p1 = ctrl_local[0], ctrl_local[-1]
            if any(obs.seg_hit(p0, p1) for obs in obstacles):
                hits.append((a, b))
            return
        L, R = de_casteljau_split(ctrl_local, 0.5)
        m = 0.5 * (a + b)
        rec(L, a, m, depth + 1)
        rec(R, m, b, depth + 1)

    rec(ctrl, t0, t1, 0)
    hits.sort()

    # 구간 병합
    merged = []
    for seg in hits:
        if not merged or seg[0] > merged[-1][1] + 1e-6:
            merged.append(list(seg))
        else:
            merged[-1][1] = max(merged[-1][1], seg[1])
    return [(float(a), float(b)) for (a, b) in merged]


# ------------------------------
# ROS2 노드
# ------------------------------
class PathGenerator(Node):
    """
    2개의 클릭 지점으로 선분을 만들고, 선분을 토대로
    랜덤 초기 3차 베지어를 구성한 뒤 기존 방식으로 안전 보정하여 /path 발행.
    """

    def __init__(self):
        super().__init__("path_generator")

        # === 퍼블리셔 ===
        self.publisher_ = self.create_publisher(Path, "/path", 10)

        # === 구독자 ===
        self.create_subscription(
            PointStamped, "/clicked_point", self.clicked_point_callback, 10
        )

        qos_map = QoSProfile(depth=1)
        qos_map.reliability = ReliabilityPolicy.RELIABLE
        qos_map.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.create_subscription(OccupancyGrid, "/map", self.map_callback, qos_map)

        # === 파라미터 ===
        self.robot_radius = 0.20      # [m]
        self.safety_margin = 0.05     # [m]
        self.samples_per_curve = 80   # Path 샘플 개수
        self.flat_eps = 5e-3          # 디카스텔쥬 평탄성 임계
        self.occ_threshold = 100      # 점유판정 기준

        # === 내부 상태 ===
        self.clicked_pairs: List[np.ndarray] = []  # 3D 포인트 누적 (두 점 단위로 처리)
        self.map_info = None
        self.obstacles: List[Obstacle] = []
        self.rng = np.random.default_rng()         # 랜덤 초기화 전용

        self.get_logger().info(
            "✅ PathGenerator: 2-click → segment → random Bezier init → safe path"
        )

    # ----------------------------------------------------------------
    # /map 콜백: OccupancyGrid → 원형 장애물 세트 추출
    # ----------------------------------------------------------------
    def map_callback(self, msg: OccupancyGrid):
        self.map_info = msg.info
        width = msg.info.width
        height = msg.info.height
        res = msg.info.resolution
        ox = msg.info.origin.position.x
        oy = msg.info.origin.position.y

        grid = np.array(msg.data, dtype=np.int16).reshape(height, width)

        # 셀 대각선의 절반 + 로봇 반경 + 마진 → 보수적 반경
        r_cell = res * math.sqrt(2) * 0.5
        inflated_r = r_cell + self.robot_radius + self.safety_margin

        obstacles: List[Obstacle] = []
        occ_idx = np.argwhere(grid >= self.occ_threshold)
        for (iy, ix) in occ_idx:
            cx = ox + (ix + 0.5) * res
            cy = oy + (iy + 0.5) * res
            obstacles.append(Obstacle(circle=((cx, cy), inflated_r)))

        self.obstacles = obstacles
        self.get_logger().info(
            f"/map 갱신 — 장애물(원) {len(obstacles)}개, r≈{inflated_r:.3f} m"
        )

    # ----------------------------------------------------------------
    # /clicked_point 콜백: 2개 모이면 선분→랜덤 초기 베지어 생성
    # ----------------------------------------------------------------
    def clicked_point_callback(self, msg: PointStamped):
        self.clicked_pairs.append(
            np.array([msg.point.x, msg.point.y, msg.point.z], dtype=float)
        )
        self.get_logger().info(
            f"[{len(self.clicked_pairs)}] 지점 추가: x={msg.point.x:.3f}, y={msg.point.y:.3f}"
        )

        if len(self.clicked_pairs) % 2 == 0:
            if self.map_info is None:
                self.get_logger().warn("⚠️ 아직 /map 데이터를 받지 못함. 맵 수신 후 생성하세요.")
                return

            p0 = self.clicked_pairs[-2]
            p3 = self.clicked_pairs[-1]
            ctrl4 = self.build_initial_ctrl_from_segment(p0, p3)
            self.get_logger().info("🟦 2개 지점 수신 → 랜덤 초기 베지어 생성 → 안전 보정/발행")
            self.generate_and_publish_bezier_path(ctrl4)

    # ----------------------------------------------------------------
    # 선분 기반 랜덤 초기 3차 베지어 생성 (t1=0.3, t2=0.6, offset=|seg|/10)
    # ----------------------------------------------------------------
    def build_initial_ctrl_from_segment(self, p0_3d: np.ndarray, p3_3d: np.ndarray) -> List[np.ndarray]:
        # 기본 점
        p0 = p0_3d.copy()
        p3 = p3_3d.copy()

        # 선분 벡터 및 길이
        dx, dy = p3[0] - p0[0], p3[1] - p0[1]
        L = math.hypot(dx, dy)
        if L < 1e-9:
            # 두 점이 너무 가까우면 아주 작은 가짜 선분 생성
            dx, dy, L = 1e-3, 0.0, 1e-3

        # 단위 접선 / 법선
        tx, ty = dx / L, dy / L
        nx, ny = -ty, tx  # 좌측 법선

        # 파라미터 및 오프셋
        t1, t2 = 0.3, 0.6
        base_off = L / 10.0  # 요구 사항

        # 무작위 좌/우 및 크기 가변(±20%)
        s1 = 1.0 if self.rng.random() < 0.5 else -1.0
        s2 = 1.0 if self.rng.random() < 0.5 else -1.0
        k1 = float(self.rng.uniform(0.8, 1.2))
        k2 = float(self.rng.uniform(0.8, 1.2))

        # 선분 위 보간점
        q1x, q1y = (p0[0] + t1 * dx, p0[1] + t1 * dy)
        q2x, q2y = (p0[0] + t2 * dx, p0[1] + t2 * dy)

        # 제어점 P1, P2 (법선 방향 오프셋 적용)
        p1 = np.array([q1x + s1 * k1 * base_off * nx,
                       q1y + s1 * k1 * base_off * ny,
                       (1 - t1) * p0[2] + t1 * p3[2]], dtype=float)
        p2 = np.array([q2x + s2 * k2 * base_off * nx,
                       q2y + s2 * k2 * base_off * ny,
                       (1 - t2) * p0[2] + t2 * p3[2]], dtype=float)

        return [p0, p1, p2, p3]

    # ----------------------------------------------------------------
    # 안전 곡선 계획기: 기존 충돌-구간 기반 CP 외측 밀기
    # ----------------------------------------------------------------
    def plan_safe_curve(self, ctrl_3d: Sequence[np.ndarray]) -> List[Point]:
        if len(ctrl_3d) != 4:
            return [(float(p[0]), float(p[1])) for p in ctrl_3d]

        ctrl2d: List[Point] = [(float(p[0]), float(p[1])) for p in ctrl_3d]
        obstacles = self.obstacles
        if not obstacles:
            return ctrl2d

        max_passes = 40
        base_step = 0.05
        k = 0.8

        for _ in range(max_passes):
            intervals = find_intervals_bezier_hits(
                ctrl2d, obstacles, flat_eps=self.flat_eps, max_depth=28
            )
            if not intervals:
                break

            moved = False
            for (a, b) in intervals:
                for tmid in (a, 0.5 * (a + b), b):
                    xmid, ymid = bezier_eval(ctrl2d, tmid)

                    best_obs = None
                    best_d = 1e9
                    best_c = None
                    best_r = None
                    for obs in obstacles:
                        (c, r) = obs.circle
                        d = math.hypot(xmid - c[0], ymid - c[1]) - r
                        if d < best_d:
                            best_d = d
                            best_obs = obs
                            best_c, best_r = c, r
                    if best_obs is None:
                        continue

                    vx, vy = (xmid - best_c[0], ymid - best_c[1])
                    nrm = math.hypot(vx, vy) + 1e-12
                    nx, ny = vx / nrm, vy / nrm

                    dist = math.hypot(xmid - best_c[0], ymid - best_c[1])
                    penetr = max(0.0, best_r - dist)
                    push = max(base_step, k * (penetr + self.safety_margin))

                    P = list(ctrl2d)
                    P[1] = (P[1][0] + push * nx, P[1][1] + push * ny)
                    P[2] = (P[2][0] + push * nx, P[2][1] + push * ny)
                    ctrl2d = P
                    moved = True

            if not moved:
                base_step *= 1.5

        return ctrl2d

    # ----------------------------------------------------------------
    # 베지어 곡선 생성(안전 보정 포함) 및 Path 발행
    # ----------------------------------------------------------------
    def generate_and_publish_bezier_path(self, control_points: Sequence[np.ndarray]):
        safe_ctrl2d = self.plan_safe_curve(control_points)

        path_msg = Path()
        now = self.get_clock().now().to_msg()
        path_msg.header.stamp = now
        path_msg.header.frame_id = "map"

        poses: List[PoseStamped] = []
        N = max(10, int(self.samples_per_curve))
        for i in range(N):
            t = float(i) / float(N - 1)
            x, y = bezier_eval(safe_ctrl2d, t)
            z = float(
                (1 - t) ** 3 * control_points[0][2]
                + 3 * (1 - t) ** 2 * t * control_points[1][2]
                + 3 * (1 - t) * t ** 2 * control_points[2][2]
                + t ** 3 * control_points[3][2]
            )
            ps = PoseStamped()
            ps.header.stamp = now
            ps.header.frame_id = "map"
            ps.pose.position.x = x
            ps.pose.position.y = y
            ps.pose.position.z = z
            ps.pose.orientation.w = 1.0
            poses.append(ps)

        path_msg.poses = poses
        self.publisher_.publish(path_msg)

        remain = find_intervals_bezier_hits(
            safe_ctrl2d, self.obstacles, flat_eps=self.flat_eps, max_depth=28
        )
        if remain:
            self.get_logger().warn(
                f"⚠️ 충돌 의심 구간 잔존: {[(round(a,3), round(b,3)) for (a,b) in remain]}"
            )
        else:
            self.get_logger().info(f"✅ 안전 경로 발행 완료: 샘플 {len(poses)}개")

# ------------------------------
# main
# ------------------------------
def main(args=None):
    rp.init(args=args)
    node = PathGenerator()
    try:
        rp.spin(node)
    finally:
        node.destroy_node()
        rp.shutdown()


if __name__ == "__main__":
    main()
