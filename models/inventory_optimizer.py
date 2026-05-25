"""
Inventory Optimizer Module
Calculates optimal inventory levels, reorder points, and
minimizes waste while maintaining service levels.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta


class InventoryOptimizer:
    """
    Optimizes inventory levels using economic order quantity (EOQ),
    safety stock calculations, and ABC analysis.
    """

    def __init__(self):
        self.inventory_data: Dict[str, Dict] = {}
        self.orders: List[Dict] = []
        self.waste_log: List[Dict] = []

    def add_product(
        self,
        product_id: str,
        category: str,
        unit_cost: float,
        selling_price: float,
        lead_time_days: int = 7,
        shelf_life_days: Optional[int] = None,
        holding_cost_pct: float = 0.25,
    ) -> Dict:
        """Add a product to inventory management."""
        product = {
            "product_id": product_id,
            "category": category,
            "unit_cost": unit_cost,
            "selling_price": selling_price,
            "lead_time_days": lead_time_days,
            "shelf_life_days": shelf_life_days,
            "holding_cost_pct": holding_cost_pct,
            "current_stock": 0,
            "in_transit": 0,
            "total_sold": 0,
            "total_waste": 0,
            "added_at": datetime.utcnow().isoformat(),
        }
        self.inventory_data[product_id] = product
        return product

    def update_stock(
        self, product_id: str, quantity: int, action: str = "add"
    ) -> Dict:
        """Update stock level for a product."""
        if product_id not in self.inventory_data:
            return {"error": "Product not found"}

        product = self.inventory_data[product_id]

        if action == "add":
            product["current_stock"] += quantity
        elif action == "subtract":
            product["current_stock"] = max(
                0, product["current_stock"] - quantity
            )
            product["total_sold"] += quantity
        elif action == "set":
            product["current_stock"] = quantity

        return {
            "product_id": product_id,
            "new_stock": product["current_stock"],
            "action": action,
            "quantity": quantity,
        }

    def calculate_eoq(
        self,
        annual_demand: float,
        order_cost: float,
        holding_cost: float,
    ) -> Dict:
        """
        Calculate Economic Order Quantity.
        Minimizes total inventory costs.
        """
        if holding_cost <= 0:
            holding_cost = 0.01

        eoq = np.sqrt(2 * annual_demand * order_cost / holding_cost)
        total_orders = annual_demand / eoq
        total_holding_cost = (eoq / 2) * holding_cost
        total_order_cost = total_orders * order_cost

        return {
            "eoq": int(np.ceil(eoq)),
            "annual_demand": annual_demand,
            "order_cost": order_cost,
            "holding_cost": holding_cost,
            "total_annual_cost": round(
                total_holding_cost + total_order_cost, 2
            ),
            "orders_per_year": round(total_orders, 1),
            "average_inventory": int(eoq / 2),
        }

    def calculate_reorder_point(
        self,
        daily_demand: float,
        lead_time_days: int,
        safety_stock_days: int = 7,
        service_level: float = 0.95,
    ) -> Dict:
        """
        Calculate when to reorder based on demand and lead time.
        """
        demand_during_lead = daily_demand * lead_time_days
        demand_std = daily_demand * 0.3
        safety_stock = demand_std * safety_stock_days * service_level

        reorder_point = demand_during_lead + safety_stock

        return {
            "reorder_point": int(np.ceil(reorder_point)),
            "daily_demand": round(daily_demand, 1),
            "lead_time_days": lead_time_days,
            "safety_stock": int(np.ceil(safety_stock)),
            "service_level": service_level,
            "days_of_supply": round(reorder_point / daily_demand, 1)
            if daily_demand > 0 else 0,
        }

    def calculate_safety_stock(
        self,
        demand_std: float,
        lead_time_std: float,
        avg_demand: float,
        avg_lead_time: float,
        service_level: float = 0.95,
    ) -> Dict:
        """
        Calculate optimal safety stock level.
        """
        from scipy import stats
        z_score = stats.norm.ppf(service_level)

        safety_stock = np.sqrt(
            (avg_lead_time * demand_std**2) +
            (avg_demand**2 * lead_time_std**2)
        ) * z_score

        return {
            "safety_stock": int(np.ceil(safety_stock)),
            "z_score": round(z_score, 2),
            "service_level": service_level,
            "demand_variability": demand_std,
            "lead_time_variability": lead_time_std,
        }

    def abc_analysis(self, products: List[Dict]) -> Dict:
        """
        Categorize products by value contribution (ABC analysis).
        A: High value (70% of revenue, ~20% of items)
        B: Medium value (20% of revenue, ~30% of items)
        C: Low value (10% of revenue, ~50% of items)
        """
        revenue_by_product = []
        for product in products:
            pid = product["product_id"]
            if pid not in self.inventory_data:
                continue
            info = self.inventory_data[pid]
            total_revenue = info["total_sold"] * info["selling_price"]
            revenue_by_product.append({
                "product_id": pid,
                "category": product.get("category", "unknown"),
                "total_revenue": total_revenue,
            })

        revenue_by_product.sort(
            key=lambda x: x["total_revenue"], reverse=True
        )

        total_revenue = sum(p["total_revenue"] for p in revenue_by_product)
        cumulative_pct = 0
        categories = {"A": [], "B": [], "C": []}

        for product in revenue_by_product:
            if total_revenue > 0:
                cumulative_pct += product["total_revenue"] / total_revenue
            else:
                cumulative_pct += 1 / len(revenue_by_product)

            if cumulative_pct <= 0.7:
                product["abc_class"] = "A"
                categories["A"].append(product["product_id"])
            elif cumulative_pct <= 0.9:
                product["abc_class"] = "B"
                categories["B"].append(product["product_id"])
            else:
                product["abc_class"] = "C"
                categories["C"].append(product["product_id"])

        return {
            "total_products": len(revenue_by_product),
            "total_revenue": round(total_revenue, 2),
            "categories": categories,
            "distribution": {
                "A_count": len(categories["A"]),
                "B_count": len(categories["B"]),
                "C_count": len(categories["C"]),
            },
            "product_classifications": revenue_by_product,
        }

    def optimize_stock_levels(
        self,
        product_id: str,
        daily_demand: float,
        order_cost: float = 50,
    ) -> Dict:
        """
        Calculate optimal stock levels combining EOQ and safety stock.
        """
        product = self.inventory_data.get(product_id)
        if not product:
            return {"error": "Product not found"}

        annual_demand = daily_demand * 365
        holding_cost = product["unit_cost"] * product["holding_cost_pct"]

        eoq_result = self.calculate_eoq(
            annual_demand, order_cost, holding_cost
        )

        reorder_result = self.calculate_reorder_point(
            daily_demand, product["lead_time_days"]
        )

        current_stock = product["current_stock"]
        reorder_point = reorder_result["reorder_point"]
        needs_reorder = current_stock <= reorder_point

        return {
            "product_id": product_id,
            "current_stock": current_stock,
            "recommended_order_qty": eoq_result["eoq"],
            "reorder_point": reorder_point,
            "safety_stock": reorder_result["safety_stock"],
            "needs_reorder": needs_reorder,
            "days_of_supply_left": round(
                current_stock / daily_demand, 1
            ) if daily_demand > 0 else 0,
            "annual_cost_analysis": eoq_result,
        }

    def calculate_waste_reduction(
        self, products: List[Dict]
    ) -> Dict:
        """
        Calculate potential waste reduction through better inventory management.
        """
        total_potential_waste = 0
        total_current_waste = 0
        recommendations = []

        for product in products:
            pid = product["product_id"]
            if pid not in self.inventory_data:
                continue

            info = self.inventory_data[pid]
            shelf_life = info.get("shelf_life_days")

            if shelf_life:
                overstock_days = max(
                    0,
                    info["current_stock"] / max(product.get("daily_demand", 1), 1)
                    - shelf_life,
                )
                potential_waste = overstock_days * product.get(
                    "daily_demand", 1
                ) * 0.3
            else:
                potential_waste = info["current_stock"] * 0.02

            current_waste_value = potential_waste * info["unit_cost"]
            total_potential_waste += current_waste_value
            total_current_waste += info["total_waste"] * info["unit_cost"]

            if potential_waste > info["current_stock"] * 0.1:
                recommendations.append({
                    "product_id": pid,
                    "category": info["category"],
                    "waste_risk": round(current_waste_value, 2),
                    "recommendation": "Reduce order quantity",
                })

        reduction_pct = (
            (1 - total_potential_waste / max(total_current_waste, 1)) * 100
            if total_current_waste > 0 else 25
        )

        return {
            "current_waste_value": round(total_current_waste, 2),
            "projected_waste_value": round(total_potential_waste, 2),
            "reduction_potential_pct": round(reduction_pct, 1),
            "recommendations": recommendations,
        }
