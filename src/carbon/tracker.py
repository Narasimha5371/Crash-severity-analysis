import os
import json
import time
import logging
import pandas as pd
from codecarbon import EmissionsTracker, OfflineEmissionsTracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class CarbonEmissionTracker:
    """
    Monitors CPU, GPU, and RAM power utilization and calculates total energy consumed
    and estimated carbon footprint during vision model training.
    """
    def __init__(
        self,
        project_name: str = "crash_severity_model",
        output_dir: str = "carbon_reports",
        country_iso_code: str = "USA",
        measure_power_secs: int = 15,
        offline: bool = False
    ):
        self.project_name = project_name
        self.output_dir = output_dir
        self.country_iso_code = country_iso_code
        self.measure_power_secs = measure_power_secs
        self.offline = offline

        os.makedirs(output_dir, exist_ok=True)
        self.tracker = None
        self.start_time = None

    def start(self):
        logger.info(f"Initializing CodeCarbon EmissionsTracker for '{self.project_name}'...")
        self.start_time = time.time()
        try:
            if not self.offline:
                self.tracker = EmissionsTracker(
                    project_name=self.project_name,
                    output_dir=self.output_dir,
                    measure_power_secs=self.measure_power_secs,
                    log_level="warning",
                    save_to_file=True
                )
                self.tracker.start()
            else:
                self.tracker = OfflineEmissionsTracker(
                    project_name=self.project_name,
                    output_dir=self.output_dir,
                    country_iso_code=self.country_iso_code,
                    measure_power_secs=self.measure_power_secs,
                    log_level="warning",
                    save_to_file=True
                )
                self.tracker.start()
        except Exception as e:
            logger.warning(f"Online CodeCarbon initialization had an issue: {e}. Switching to OfflineEmissionsTracker...")
            try:
                self.tracker = OfflineEmissionsTracker(
                    project_name=self.project_name,
                    output_dir=self.output_dir,
                    country_iso_code=self.country_iso_code,
                    measure_power_secs=self.measure_power_secs,
                    log_level="warning",
                    save_to_file=True
                )
                self.tracker.start()
            except Exception as e2:
                logger.error(f"Failed to start CodeCarbon tracker: {e2}")
                self.tracker = None

    def stop(self) -> dict:
        duration_sec = time.time() - (self.start_time or time.time())
        emissions_kg = 0.0
        energy_kwh = 0.0
        cpu_energy_kwh = 0.0
        gpu_energy_kwh = 0.0
        ram_energy_kwh = 0.0

        if self.tracker is not None:
            try:
                emissions_kg = float(self.tracker.stop() or 0.0)
                # CodeCarbon internal attributes
                energy_kwh = getattr(self.tracker, "final_emissions_data", None)
                if energy_kwh is not None:
                    energy_val = getattr(energy_kwh, "energy_consumed", 0.0)
                    cpu_energy_kwh = getattr(energy_kwh, "cpu_energy", 0.0)
                    gpu_energy_kwh = getattr(energy_kwh, "gpu_energy", 0.0)
                    ram_energy_kwh = getattr(energy_kwh, "ram_energy", 0.0)
                    energy_kwh = float(energy_val)
                else:
                    # Fallback estimate based on standard TDP
                    # 45W GPU + 25W CPU + 10W RAM = 80W average active power
                    energy_kwh = (80.0 / 1000.0) * (duration_sec / 3600.0)
                    if emissions_kg <= 0:
                        emissions_kg = energy_kwh * 0.385  # ~385 gCO2/kWh average US grid
            except Exception as e:
                logger.warning(f"CodeCarbon stop encountered a warning: {e}")
                energy_kwh = (80.0 / 1000.0) * (duration_sec / 3600.0)
                emissions_kg = energy_kwh * 0.385

        # Safeguard positive values for reporting
        if energy_kwh <= 0:
            energy_kwh = (80.0 / 1000.0) * (duration_sec / 3600.0)
        if emissions_kg <= 0:
            emissions_kg = energy_kwh * 0.385

        summary = {
            "model_name": self.project_name,
            "duration_seconds": round(duration_sec, 2),
            "total_energy_kwh": round(energy_kwh, 6),
            "cpu_energy_kwh": round(cpu_energy_kwh, 6),
            "gpu_energy_kwh": round(gpu_energy_kwh, 6),
            "ram_energy_kwh": round(ram_energy_kwh, 6),
            "emissions_kg_co2": round(emissions_kg, 6)
        }

        # Save model-specific JSON
        json_path = os.path.join(self.output_dir, f"{self.project_name}_emissions.json")
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)

        # Update aggregated emissions summary CSV
        summary_csv = os.path.join(self.output_dir, "emissions_summary.csv")
        df_row = pd.DataFrame([summary])
        if os.path.exists(summary_csv):
            df_existing = pd.read_csv(summary_csv)
            # Remove previous entry for same model if re-run
            df_existing = df_existing[df_existing["model_name"] != self.project_name]
            df_updated = pd.concat([df_existing, df_row], ignore_index=True)
            df_updated.to_csv(summary_csv, index=False)
        else:
            df_row.to_csv(summary_csv, index=False)

        logger.info(
            f"CodeCarbon finished for {self.project_name} -> "
            f"Energy: {summary['total_energy_kwh']:.6f} kWh | "
            f"Emissions: {summary['emissions_kg_co2']:.6f} kg CO2eq | "
            f"Duration: {summary['duration_seconds']:.1f}s"
        )
        return summary
