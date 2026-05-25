"""
Warehouse Data Client
Manages warehouse operations data including stock levels,
shipments, and logistics records.
"""

import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from collections import defaultdict


class WarehouseClient:
    """
    Client for managing warehouse data, tracking shipments,
    and analyzing logistics performance.
    """

    REGIONS = {
        "north_america": {
            "warehouses": [
                {"id": "WH-NA-001", "name": "Chicago Central", "lat": 41.88, "lon": -87.63},
                {"id": "WH-NA-002", "name": "Los Angeles West", "lat": 34.05, "lon": -118.24},
            ],
            "cities": ["New York", "Chicago", "Los Angeles", "Houston", "Toronto"],
        },
        "europe": {
            "warehouses": [
                {"id": "WH-EU-001", "name": "Rotterdam Hub", "lat": 51.92, "lon": 4.48},
                {"id": "WH-EU-002", "name": "Frankfurt Center", "lat": 50.11, "lon": 8.68},
            ],
            "cities": ["London", "Berlin", "Paris", "Amsterdam", "Milan"],
        },
        "asia": {
            "warehouses": [
                {"id": "WH-AS-001", "name": "Shanghai Port", "lat": 31.23, "lon": 121.47},
                {"id": "WH-AS-002", "name": "Singapore Hub", "lat": 1.35, "lon": 103.82},
            ],
            "cities": ["Tokyo", "Shanghai", "Mumbai", "Seoul", "Singapore"],
        },
    }

    PRODUCT_CATALOG = [
        {"sku": "ELEC-001", "name": "Wireless Headphones", "category": "electronics", "weight_kg": 0.3, "unit_cost": 45.00},
        {"sku": "ELEC-002", "name": "Bluetooth Speaker", "category": "electronics", "weight_kg": 0.8, "unit_cost": 65.00},
        {"sku": "CLTH-001", "name": "Cotton T-Shirt", "category": "clothing", "weight_kg": 0.2, "unit_cost": 12.00},
        {"sku": "CLTH-002", "name": "Running Shoes", "category": "clothing", "weight_kg": 0.6, "unit_cost": 55.00},
        {"sku": "GROC-001", "name": "Organic Rice (5kg)", "category": "groceries", "weight_kg": 5.0, "unit_cost": 8.00},
        {"sku": "GROC-002", "name": "Olive Oil (1L)", "category": "groceries", "weight_kg": 1.0, "unit_cost": 15.00},
        {"sku": "HLTH-001", "name": "Multivitamins (60ct)", "category": "health", "weight_kg": 0.2, "unit_cost": 22.00},
        {"sku": "HLTH-002", "name": "Hand Sanitizer", "category": "health", "weight_kg": 0.3, "unit_cost": 5.00},
    ]

    def __init__(self):
        self.shipments: List[Dict] = []
        self.inventory_records: Dict[str, List[Dict]] = defaultdict(list)
        self._generate_initial_data()

    def _generate_initial_data(self):
        """Generate realistic historical shipment data."""
        np.random.seed(42)

        for product in self.PRODUCT_CATALOG:
            for region_name, region_data in self.REGIONS.items():
                for warehouse in region_data["warehouses"]:
                    for city in region_data["cities"]:
                        num_shipments = np.random.randint(5, 20)
                        for _ in range(num_shipments):
                            days_ago = np.random.randint(1, 180)
                            ship_date = datetime.utcnow() - timedelta(days=days_ago)
                            transit_days = np.random.randint(1, 10)

                            status = "delivered"
                            if days_ago < 3:
                                status = np.random.choice(["in_transit", "delivered", "pending"])

                            self.shipments.append({
                                "shipment_id": f"SHIP-{len(self.shipments) + 1:08d}",
                                "product_sku": product["sku"],
                                "product_name": product["name"],
                                "category": product["category"],
                                "origin_warehouse": warehouse["id"],
                                "origin_warehouse_name": warehouse["name"],
                                "destination_city": city,
                                "region": region_name,
                                "quantity": np.random.randint(10, 200),
                                "weight_kg": round(product["weight_kg"] * np.random.randint(10, 200), 2),
                                "shipping_cost": round(np.random.uniform(5, 500), 2),
                                "transit_days": transit_days,
                                "shipped_date": ship_date.strftime("%Y-%m-%d"),
                                "status": status,
                                "on_time": np.random.random() > 0.12,
                                "damage_rate": round(np.random.random() * 0.02, 4),
                            })

    def get_shipment_summary(
        self,
        region: Optional[str] = None,
        category: Optional[str] = None,
        days: int = 30,
    ) -> Dict:
        """Get shipment analytics summary."""
        cutoff = datetime.utcnow() - timedelta(days=days)

        filtered = [
            s for s in self.shipments
            if datetime.strptime(s["shipped_date"], "%Y-%m-%d") > cutoff
        ]

        if region:
            filtered = [s for s in filtered if s["region"] == region]
        if category:
            filtered = [s for s in filtered if s["category"] == category]

        if not filtered:
            return {"total_shipments": 0, "total_cost": 0}

        total_cost = sum(s["shipping_cost"] for s in filtered)
        total_weight = sum(s["weight_kg"] for s in filtered)
        on_time_count = sum(1 for s in filtered if s["on_time"])
        damaged_count = sum(1 for s in filtered if s["damage_rate"] > 0.01)

        status_counts = defaultdict(int)
        for s in filtered:
            status_counts[s["status"]] += 1

        category_costs = defaultdict(float)
        for s in filtered:
            category_costs[s["category"]] += s["shipping_cost"]

        return {
            "period_days": days,
            "total_shipments": len(filtered),
            "total_cost": round(total_cost, 2),
            "avg_cost_per_shipment": round(total_cost / len(filtered), 2),
            "total_weight_kg": round(total_weight, 2),
            "on_time_delivery_rate": round(on_time_count / len(filtered) * 100, 1),
            "damage_rate": round(damaged_count / len(filtered) * 100, 2),
            "status_breakdown": dict(status_counts),
            "cost_by_category": dict(category_costs),
        }

    def get_warehouse_utilization(self) -> List[Dict]:
        """Get utilization data for all warehouses."""
        warehouse_stats = defaultdict(lambda: {
            "shipments": 0, "total_cost": 0, "total_weight": 0
        })

        for shipment in self.shipments:
            wid = shipment["origin_warehouse"]
            warehouse_stats[wid]["shipments"] += 1
            warehouse_stats[wid]["total_cost"] += shipment["shipping_cost"]
            warehouse_stats[wid]["total_weight"] += shipment["weight_kg"]

        results = []
        for region_name, region_data in self.REGIONS.items():
            for warehouse in region_data["warehouses"]:
                stats = warehouse_stats.get(
                    warehouse["id"],
                    {"shipments": 0, "total_cost": 0, "total_weight": 0},
                )
                results.append({
                    "warehouse_id": warehouse["id"],
                    "name": warehouse["name"],
                    "region": region_name,
                    "total_shipments": stats["shipments"],
                    "total_cost": round(stats["total_cost"], 2),
                    "total_weight_kg": round(stats["total_weight"], 2),
                    "utilization_pct": round(
                        min(100, stats["shipments"] / 500 * 100), 1
                    ),
                })

        return sorted(results, key=lambda x: x["total_shipments"], reverse=True)

    def get_product_catalog(self) -> List[Dict]:
        """Return the product catalog."""
        return self.PRODUCT_CATALOG

    def get_region_list(self) -> List[str]:
        """Return list of supported regions."""
        return list(self.REGIONS.keys())
