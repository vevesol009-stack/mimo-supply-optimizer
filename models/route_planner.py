"""
Route Planner Module
Optimizes delivery routes using nearest neighbor heuristic
and 2-opt local search improvement.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
from math import radians, cos, sin, asin, sqrt


class RoutePlanner:
    """
    Plans and optimizes delivery routes to minimize distance and cost.
    Uses nearest neighbor heuristic with 2-opt improvement.
    """

    def __init__(self):
        self.warehouses: Dict[str, Dict] = {}
        self.deliveries: List[Dict] = []
        self.optimized_routes: Dict[str, Dict] = {}

    def add_warehouse(
        self,
        warehouse_id: str,
        name: str,
        latitude: float,
        longitude: float,
        capacity: int = 10000,
    ) -> Dict:
        """Register a warehouse location."""
        warehouse = {
            "warehouse_id": warehouse_id,
            "name": name,
            "latitude": latitude,
            "longitude": longitude,
            "capacity": capacity,
            "current_load": 0,
            "products_stored": [],
        }
        self.warehouses[warehouse_id] = warehouse
        return warehouse

    def add_delivery_point(
        self,
        point_id: str,
        name: str,
        latitude: float,
        longitude: float,
        demand: int = 10,
        priority: str = "normal",
        time_window: Tuple[int, int] = (8, 18),
    ) -> Dict:
        """Add a delivery destination."""
        point = {
            "point_id": point_id,
            "name": name,
            "latitude": latitude,
            "longitude": longitude,
            "demand": demand,
            "priority": priority,
            "time_window": time_window,
        }
        self.deliveries.append(point)
        return point

    def haversine_distance(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
    ) -> float:
        """Calculate great-circle distance between two points in km."""
        lat1, lon1, lat2, lon2 = map(
            radians, [lat1, lon1, lat2, lon2]
        )
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
        return 2 * 6371 * asin(sqrt(a))

    def nearest_neighbor_route(
        self,
        start_lat: float,
        start_lon: float,
        points: List[Dict],
    ) -> Tuple[List[Dict], float]:
        """
        Build initial route using nearest neighbor heuristic.
        Returns ordered route and total distance.
        """
        remaining = points.copy()
        route = []
        current_lat, current_lon = start_lat, start_lon
        total_distance = 0

        while remaining:
            best_dist = float("inf")
            best_idx = 0

            for i, point in enumerate(remaining):
                dist = self.haversine_distance(
                    current_lat, current_lon,
                    point["latitude"], point["longitude"],
                )
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i

            nearest = remaining.pop(best_idx)
            route.append(nearest)
            total_distance += best_dist
            current_lat = nearest["latitude"]
            current_lon = nearest["longitude"]

        return route, total_distance

    def two_opt_improve(
        self,
        route: List[Dict],
        start_lat: float,
        start_lon: float,
        max_iterations: int = 100,
    ) -> Tuple[List[Dict], float]:
        """
        Improve route using 2-opt local search.
        Reverses segments to find shorter paths.
        """
        if len(route) <= 3:
            return route, self._calculate_route_distance(
                route, start_lat, start_lon
            )

        def swap_two_opt(rt, i, k):
            new_rt = rt[:i] + rt[i:k + 1][::-1] + rt[k + 1:]
            return new_rt

        best_route = route[:]
        best_distance = self._calculate_route_distance(
            best_route, start_lat, start_lon
        )

        improved = True
        iteration = 0

        while improved and iteration < max_iterations:
            improved = False
            iteration += 1

            for i in range(1, len(best_route) - 1):
                for k in range(i + 1, len(best_route)):
                    new_route = swap_two_opt(best_route, i, k)
                    new_distance = self._calculate_route_distance(
                        new_route, start_lat, start_lon
                    )

                    if new_distance < best_distance:
                        best_route = new_route
                        best_distance = new_distance
                        improved = True

        return best_route, best_distance

    def _calculate_route_distance(
        self,
        route: List[Dict],
        start_lat: float,
        start_lon: float,
    ) -> float:
        """Calculate total distance of a route from start point."""
        if not route:
            return 0

        total = self.haversine_distance(
            start_lat, start_lon,
            route[0]["latitude"], route[0]["longitude"],
        )

        for i in range(len(route) - 1):
            total += self.haversine_distance(
                route[i]["latitude"], route[i]["longitude"],
                route[i + 1]["latitude"], route[i + 1]["longitude"],
            )

        return total

    def optimize_route(
        self,
        warehouse_id: str,
        vehicle_capacity: int = 500,
        max_stops: int = 20,
    ) -> Dict:
        """
        Optimize delivery route from a warehouse.
        Respects vehicle capacity constraints.
        """
        warehouse = self.warehouses.get(warehouse_id)
        if not warehouse:
            return {"error": "Warehouse not found"}

        if not self.deliveries:
            return {"error": "No delivery points available"}

        # Sort by priority then distance
        sorted_deliveries = sorted(
            self.deliveries,
            key=lambda x: (
                0 if x["priority"] == "urgent"
                else 1 if x["priority"] == "high"
                else 2,
                self.haversine_distance(
                    warehouse["latitude"], warehouse["longitude"],
                    x["latitude"], x["longitude"],
                ),
            ),
        )

        # Split into batches respecting capacity
        routes = []
        current_batch = []
        current_load = 0

        for delivery in sorted_deliveries:
            if current_load + delivery["demand"] > vehicle_capacity:
                if current_batch:
                    routes.append(current_batch)
                current_batch = [delivery]
                current_load = delivery["demand"]
            else:
                current_batch.append(delivery)
                current_load += delivery["demand"]

            if len(current_batch) >= max_stops:
                routes.append(current_batch)
                current_batch = []
                current_load = 0

        if current_batch:
            routes.append(current_batch)

        # Optimize each route
        optimized_results = []
        total_distance = 0
        total_cost = 0

        for route_idx, batch in enumerate(routes):
            # Initial route
            nn_route, nn_dist = self.nearest_neighbor_route(
                warehouse["latitude"],
                warehouse["longitude"],
                batch,
            )

            # Improve with 2-opt
            opt_route, opt_dist = self.two_opt_improve(
                nn_route,
                warehouse["latitude"],
                warehouse["longitude"],
            )

            improvement = (
                (nn_dist - opt_dist) / nn_dist * 100
                if nn_dist > 0 else 0
            )

            route_cost = opt_dist * 1.5  # $1.50 per km

            optimized_results.append({
                "route_id": f"R{route_idx + 1:03d}",
                "stops": len(opt_route),
                "total_load": sum(s["demand"] for s in opt_route),
                "total_distance_km": round(opt_dist, 2),
                "total_cost_usd": round(route_cost, 2),
                "estimated_time_hours": round(opt_dist / 60, 1),
                "improvement_pct": round(improvement, 1),
                "waypoints": [
                    {
                        "point_id": wp["point_id"],
                        "name": wp["name"],
                        "demand": wp["demand"],
                        "priority": wp["priority"],
                        "latitude": wp["latitude"],
                        "longitude": wp["longitude"],
                    }
                    for wp in opt_route
                ],
            })

            total_distance += opt_dist
            total_cost += route_cost

        return {
            "warehouse_id": warehouse_id,
            "total_routes": len(optimized_results),
            "total_distance_km": round(total_distance, 2),
            "total_cost_usd": round(total_cost, 2),
            "total_stops": sum(r["stops"] for r in optimized_results),
            "avg_improvement_pct": round(
                np.mean([r["improvement_pct"] for r in optimized_results]),
                1,
            ),
            "routes": optimized_results,
        }

    def get_cost_analysis(self) -> Dict:
        """Analyze delivery costs across all routes."""
        total_cost = sum(
            route.get("total_cost_usd", 0)
            for route in self.optimized_routes.values()
        )

        return {
            "total_routes": len(self.optimized_routes),
            "total_estimated_cost": round(total_cost, 2),
            "avg_cost_per_route": round(
                total_cost / max(len(self.optimized_routes), 1), 2
            ),
            "warehouses_used": list(self.warehouses.keys()),
        }
