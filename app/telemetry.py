from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, Info, generate_latest


class Telemetry:
    def __init__(self):
        self.registry = registry = CollectorRegistry()
        self.requests = Counter(
            "taxi_requests", "Inference requests by outcome", ["outcome"], registry=registry
        )
        for outcome in ("success", "error"):
            self.requests.labels(outcome)
        self.duration = Histogram(
            "taxi_request_seconds", "Request handling time", registry=registry
        )
        self.inference = Histogram(
            "taxi_inference_seconds", "Model inference time", registry=registry
        )
        self.passengers = Counter(
            "taxi_passenger_trips", "Successful trips by passenger count", ["passengers"],
            registry=registry,
        )
        for count in range(1, 9):
            self.passengers.labels(str(count))
        self.model_ready = Gauge("taxi_model_ready", "Models loaded", registry=registry)
        self.mean_fare = Gauge("taxi_mean_fare_usd", "Mean prediction in window", registry=registry)
        self.mean_distance = Gauge(
            "taxi_mean_distance_miles", "Mean distance in window", registry=registry
        )
        self.expensive_share = Gauge(
            "taxi_expensive_share", "Expensive trip share in window", registry=registry
        )
        self.drift = Gauge("taxi_data_drift", "Data drift decision", registry=registry)
        self.drift_share = Gauge(
            "taxi_drift_share", "Share of inputs with drift", registry=registry
        )
        self.window = Gauge("taxi_window_size", "Successful requests in window", registry=registry)
        self.checked = Gauge(
            "taxi_drift_checked_timestamp_seconds", "Last check timestamp", registry=registry
        )

        self.quality = {
            key: Gauge(f"taxi_quality_{key}", f"Model quality {key}", registry=registry)
            for key in ("rmse", "mae", "accuracy", "f1", "roc_auc", "rmse_ratio", "f1_ratio",
                        "degraded", "size")
        }
        self.model = Info("taxi_model", "Active model version", registry=registry)

    def observe(self, status, duration, inference_seconds, inputs):
        self.requests.labels("success" if status == 200 else "error").inc()
        self.duration.observe(duration)
        if inference_seconds is not None:
            self.inference.observe(inference_seconds)
        if status == 200:
            self.passengers.labels(str(inputs["passenger_count"])).inc()

    def render(self, rows, status, model_ready, quality, version):
        self.model.info({"version": version or ""})
        for key, gauge in self.quality.items():
            value = quality.get(key)
            gauge.set(value if value is not None else float("nan"))
        self.model_ready.set(model_ready)
        for gauge, values in (
            (self.mean_fare, [row["predicted_total_usd"] for row in rows]),
            (self.mean_distance, [row["inputs"]["trip_distance"] for row in rows]),
            (self.expensive_share, [row["expensive_trip"] for row in rows]),
        ):
            gauge.set(sum(values) / len(values) if values else float("nan"))
        for gauge, value in (
            (self.drift, status.get("drift_detected")),
            (self.drift_share, status.get("drift_share")),
            (self.checked, status.get("checked_at")),
        ):
            gauge.set(value if value is not None else float("nan"))
        self.window.set(len(rows))
        return generate_latest(self.registry)
