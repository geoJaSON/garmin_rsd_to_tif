"""Run a mosaic in a child process and deliver its progress to the desktop queue."""

from contextlib import redirect_stdout
from dataclasses import asdict
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import shutil
import subprocess
import sys
import tempfile
import threading

from mosaic_job import MosaicSettings, plan_outputs


def _worker_main():
    events = sys.stdout

    def emit(**event):
        print(json.dumps(event), file=events, flush=True)

    try:
        request = json.load(sys.stdin)
        with redirect_stdout(sys.stderr):
            from garmin_mosaic import process_single_rsd

            process_single_rsd(
                request["input"], settings=MosaicSettings(**request["settings"]),
                output_root=request["stage_dir"],
                on_stage=lambda stage: emit(type="stage", stage=stage),
            )
    except Exception as exc:
        emit(type="error", message=str(exc) or type(exc).__name__)
        return 1
    return 0


def _publish(staged, destination):
    """Install only products recorded by this run, publishing its report last."""
    report = json.loads(staged.report_path.read_text(encoding="utf-8"))
    products = []

    def final_path(staged_path):
        source = Path(staged_path)
        target = destination.base_dir / source.relative_to(staged.base_dir)
        products.append((source, target))
        return str(target)

    report["outputs"] = {key: final_path(path) for key, path in report["outputs"].items()}
    report["metadata_files"] = [final_path(path) for path in report.get("metadata_files", [])]
    staged.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    products.append((staged.report_path, destination.report_path))

    # Backups share the destination filesystem. If a rename fails (e.g. an open
    # TIFF on Windows), put all preceding files back before reporting the error.
    backups = Path(tempfile.mkdtemp(prefix=".garmin-backup-", dir=destination.base_dir.parent))
    changes = []
    try:
        for source, target in products:
            target.parent.mkdir(parents=True, exist_ok=True)
            backup = None
            if target.is_symlink() or target.is_file():
                backup = backups / str(len(changes))
                target.replace(backup)
            changes.append((target, backup))
            source.replace(target)
    except OSError:
        recovery_errors = []
        for target, backup in reversed(changes):
            try:
                if backup is not None:
                    backup.replace(target)
                elif target.is_file():
                    target.unlink()
            except OSError as exc:
                recovery_errors.append(f"{backup or target}: {exc}")
        if recovery_errors:
            raise OSError("Could not restore prior outputs. " + "\n".join(recovery_errors))
        shutil.rmtree(backups)
        raise
    shutil.rmtree(backups)
    return report


class RunningJob:
    def __init__(self, source, settings, output_root):
        self._events = SimpleQueue()
        threading.Thread(target=self._run, args=(source, settings, output_root)).start()

    def poll_events(self):
        """Return pending stage events followed by one done or error event on exit."""
        events = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except Empty:
                return events

    def _run(self, source, settings, output_root):
        try:
            destination = plan_outputs(source, output_root)
            parent = destination.base_dir.parent
            parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".garmin-run-", dir=parent) as stage_dir:
                self._convert(source, settings, stage_dir)
                self._events.put({"type": "stage", "stage": "Saving outputs"})
                report = _publish(plan_outputs(source, stage_dir), destination)
            result = {"type": "done", "report": report}
        except Exception as exc:
            result = {"type": "error", "message": str(exc) or type(exc).__name__}
        self._events.put(result)

    def _convert(self, source, settings, stage_dir):
        request = json.dumps({"input": str(source), "settings": asdict(settings), "stage_dir": stage_dir})
        with subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            try:
                with process.stdin:
                    process.stdin.write(request)
            except BrokenPipeError:
                pass
            message = None
            for line in process.stdout:
                event = json.loads(line)
                if event["type"] == "stage":
                    self._events.put(event)
                elif event["type"] == "error":
                    message = event["message"]
            code = process.wait()
            if code:
                raise RuntimeError(message or f"Processor exited with code {code}.")


def start_job(input_path, settings, output_root=None):
    return RunningJob(Path(input_path).expanduser().absolute(), settings, output_root)


def load_thumbnail(tif_path, max_size=(320, 180)):
    """Read a scaled intensity raster into a grayscale Tk PhotoImage payload."""
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(tif_path) as raster:
        scale = min(1, max_size[0] / raster.width, max_size[1] / raster.height)
        width = max(1, round(raster.width * scale))
        height = max(1, round(raster.height * scale))
        pixels = raster.read(1, out_shape=(height, width), resampling=Resampling.nearest)
    return f"P5\n{width} {height}\n255\n".encode("ascii") + pixels.tobytes()


if __name__ == "__main__":
    sys.exit(_worker_main())
