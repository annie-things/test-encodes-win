#!/usr/bin/env python3
"""
test-encodes-v3.py - A Python script for x264 test-encoding with VapourSynth (Windows port)
Ported from: https://git.concertos.live/pwgen/testencodes/raw/branch/master/testencodes.sh

Version 3 Features:
- Improved x264 output handling for parallel encoding mode (-j N)
- Clean console output with filtered progress lines in parallel mode
- Important messages (errors, warnings) still shown immediately
- Sequential mode unchanged (full x264 output)
- Log files maintain all output (cleaned as before)
- Final encoding summary displayed cleanly after each encode completes
- Optional --verbose-parallel flag to disable filtering and show all output

Key Improvements:
When using -j N with N > 1, x264 progress lines are filtered from console output
to prevent interleaved/messy display. The final summary line is extracted and
displayed cleanly when each encode completes. This makes parallel encoding output
much more readable while maintaining all information in log files.
"""

import argparse
import subprocess
import sys
import re
from pathlib import Path
from typing import List, Tuple, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import threading


class EncodingConfig:
    """Configuration for x264 encoding"""

    def __init__(self):
        # Default paths
        self.testscript = Path.home() / "Encoding" / "testscript.vpy"
        self.testfolder = Path.home() / "Encoding" / "tests"

        # Default x264 settings
        self.preset = "veryslow"
        self.threads = "auto"
        self.level = "4.1"
        self.badapt = "2"
        self.minkeyint = "25"
        self.vbvbufsize = "78125"
        self.vbvmaxrate = "62500"
        self.rclookahead = "240"
        self.me = "umh"
        self.direct = "auto"
        self.subme = "11"
        self.trellis = "2"
        self.crf = "20"
        self.bitrate = "5000"
        self.deblock = "-3:-3"
        self.qcomp = "0.6"
        self.ipratio = "1.30"
        self.pbratio = "1.20"
        self.aqmode = "1"
        self.aqstrength = "1.00"
        self.merange = "16"
        self.mbtree = False
        self.psyrd = "1:0"
        self.bframes = "16"
        self.ref = ""
        self.colormatrix = ""
        self.colorprim = ""
        self.sar = ""
        self.zones = ""
        self.chroma_qp_offset = ""

        # Mode and options
        self.mode = 0  # 0=none, 1=test mode, 2=output mode
        self.rcm = "crf"  # rate control method: crf or bitrate
        self.output = ""
        self.overwrite = False
        self.remove = False
        self.clean = False
        self.parallel_encodes = 1  # Number of parallel encodes
        self.verbose_parallel = False  # Show all x264 output even in parallel mode

        # Test parameters
        self.testset = ""
        self.min_val = 0.0
        self.max_val = 0.0
        self.interval = 0.0
        self.value1 = ""
        self.value2 = ""


def get_cpu_count() -> int:
    """Get the number of available CPU cores"""
    try:
        return multiprocessing.cpu_count()
    except NotImplementedError:
        return 1


def calculate_threads_per_encode(threads_config: str, parallel_encodes: int) -> str:
    """Calculate threads per encode based on total threads and parallel count"""
    if parallel_encodes == 1:
        return threads_config

    if threads_config.lower() == "auto":
        total_threads = get_cpu_count()
    else:
        try:
            total_threads = int(threads_config)
        except ValueError:
            # If invalid, default to auto
            total_threads = get_cpu_count()

    threads_per_encode = max(1, total_threads // parallel_encodes)
    return str(threads_per_encode)


_TEST_VALUE_PATTERN = re.compile(r"^-?\d+(?:\.\d+)?(?:[_:]-?\d+(?:\.\d+)?)*$")


def is_test_value_token(token: str) -> bool:
    """Return True if token looks like a numeric test/range value."""
    return bool(_TEST_VALUE_PATTERN.fullmatch(token))


def parse_min_max_range(
    parser: argparse.ArgumentParser,
    range_str: str,
    label: str,
    allow_descending: bool = False
) -> Tuple[float, float]:
    """Parse a min_max range and optionally allow descending ordering."""
    parts = range_str.split('_', 1)
    if len(parts) != 2:
        parser.error(f"Invalid range for {label}: expected min_max, got '{range_str}'")

    try:
        min_val = float(parts[0])
        max_val = float(parts[1])
    except ValueError:
        parser.error(f"Invalid numeric range for {label}: '{range_str}'")

    if min_val > max_val and not allow_descending:
        parser.error(f"Invalid range for {label}: min must be <= max, got '{range_str}'")

    return min_val, max_val


def get_test_subfolder_name(testset: str) -> str:
    """Map testset names to output subfolder names."""
    if testset in ["deblock-strength", "deblock-threshold", "deblock_dual"]:
        return "deblock"
    return testset


class X264Encoder:
    """Handles x264 encoding operations"""

    def __init__(self, config: EncodingConfig, encode_prefix: str = ""):
        self.config = config
        self.encoded_files = []  # Track all encoded files for preview generation
        self.encoded_files_lock = threading.Lock()  # Thread-safe access to encoded_files
        self.print_lock = threading.Lock()  # Thread-safe printing
        self.encode_prefix = encode_prefix  # Prefix for log messages (e.g., "[1/4] ")

    def safe_print(self, message: str, end: str = '\n'):
        """Thread-safe printing with optional prefix"""
        with self.print_lock:
            if self.encode_prefix:
                print(f"{self.encode_prefix}{message}", end=end)
            else:
                print(message, end=end)

    def build_common_args(self, exclude_vbv: bool = False) -> List[str]:
        """Build common x264 arguments

        Args:
            exclude_vbv: If True, exclude VBV settings (for 2-pass bitrate encodes)
        """
        args = [
            "--demuxer", "y4m", "-",
            "--preset", self.config.preset,
            # Let x264 auto-select profile based on enabled features.
            "--threads", self.config.threads,
            "--level", self.config.level,
            "--b-adapt", self.config.badapt,
            "--min-keyint", self.config.minkeyint,
        ]

        # Only add VBV settings if not excluded (exclude for 2-pass bitrate encodes)
        if not exclude_vbv:
            args.extend([
                "--vbv-bufsize", self.config.vbvbufsize,
                "--vbv-maxrate", self.config.vbvmaxrate,
            ])

        args.extend([
            "--rc-lookahead", self.config.rclookahead,
            "--me", self.config.me,
            "--direct", self.config.direct,
            "--subme", self.config.subme,
            "--trellis", self.config.trellis,
            "--no-dct-decimate",
            "--no-fast-pskip",
            "--deblock", self.config.deblock,
            "--qcomp", self.config.qcomp,
            "--ipratio", self.config.ipratio,
            "--pbratio", self.config.pbratio,
            "--aq-mode", self.config.aqmode,
            "--aq-strength", self.config.aqstrength,
            "--merange", self.config.merange,
            "--psy-rd", self.config.psyrd,
            "--bframes", self.config.bframes,
        ])

        if not self.config.mbtree:
            args.append("--no-mbtree")

        if self.config.colormatrix:
            args.extend(["--colormatrix", self.config.colormatrix])

        if self.config.colorprim:
            args.extend(["--colorprim", self.config.colorprim])

        if self.config.sar:
            args.extend(["--sar", self.config.sar])

        if self.config.zones:
            args.extend(["--zones", self.config.zones])

        if self.config.ref:
            args.extend(["--ref", self.config.ref])

        if self.config.chroma_qp_offset:
            args.extend(["--chroma-qp-offset", self.config.chroma_qp_offset])

        # Keep High-profile tool enabled for consistent behavior.
        args.append("--8x8dct")

        return args

    def encode_crf(self, output_path: Path) -> bool:
        """Single-pass CRF encode"""
        try:
            vspipe_cmd = [
                "vspipe", "-c", "y4m",
                str(self.config.testscript), "-"
            ]

            x264_cmd = ["x264"] + self.build_common_args() + [
                "--crf", self.config.crf,
                "--output", str(output_path) + '.mkv'
            ]

            return self._run_encode(vspipe_cmd, x264_cmd, output_path)

        except Exception as e:
            self.safe_print(f"Error during CRF encoding: {e}")
            return False

    def encode_bitrate(self, output_path: Path) -> bool:
        """Two-pass bitrate encode"""
        try:
            stats_file = str(output_path) + '.stats'
            output_mkv = str(output_path) + '.mkv'

            # Pass 1
            self.safe_print("\n> Pass 1")
            vspipe_cmd = [
                "vspipe", "-c", "y4m",
                str(self.config.testscript), "-"
            ]

            x264_cmd_pass1 = ["x264"] + self.build_common_args(exclude_vbv=True) + [
                "--bitrate", self.config.bitrate,
                "--pass", "1",
                "--stats", stats_file,
                "--output", output_mkv
            ]

            if not self._run_encode(vspipe_cmd, x264_cmd_pass1, output_path, pass_num=1):
                return False

            # Pass 2
            self.safe_print("\n> Pass 2")
            x264_cmd_pass2 = ["x264"] + self.build_common_args(exclude_vbv=True) + [
                "--bitrate", self.config.bitrate,
                "--pass", "2",
                "--stats", stats_file,
                "--output", output_mkv
            ]

            return self._run_encode(vspipe_cmd, x264_cmd_pass2, output_path, pass_num=2)

        except Exception as e:
            self.safe_print(f"Error during bitrate encoding: {e}")
            return False

    def _is_x264_progress_line(self, line: str) -> bool:
        """Detect if a line is an x264 progress update (noisy in parallel mode)"""
        # Progress lines contain frame count and bitrate info
        # Example: "encoded 150 frames, 45.23 fps, 1234.56 kb/s"
        return ' frames: ' in line or ('frames,' in line and 'kb/s' in line)

    def _is_important_message(self, line: str) -> bool:
        """Detect if a line contains important information that should always be shown"""
        line_lower = line.lower()
        # Always show errors, warnings, and encoding parameters
        return any(keyword in line_lower for keyword in ['error', 'warning', 'x264 ['])

    def _extract_final_summary(self, line: str) -> Optional[str]:
        """Extract final encoding summary from x264 output"""
        # Final summary line format: "encoded X frames, Y fps, Z kb/s"
        # But NOT a progress line (which uses "frames:" instead of "frames,")
        if 'encoded' in line and 'frames,' in line and 'kb/s' in line and ' frames: ' not in line:
            return line.strip()
        return None

    def _run_encode(self, vspipe_cmd: List[str], x264_cmd: List[str],
                    output_path: Path, pass_num: Optional[int] = None) -> bool:
        """Run the encoding pipeline with improved parallel output handling"""
        tmp_log = output_path.with_name(f"{output_path.name}_tmp.log")
        final_log = Path(str(output_path) + '.log')

        # Determine if we're in parallel mode
        is_parallel = self.config.parallel_encodes > 1
        final_summary = None

        try:
            # Start vspipe process
            vspipe_proc = subprocess.Popen(
                vspipe_cmd,
                stdout=subprocess.PIPE,
                # Inherit stderr so it cannot block on an unread PIPE buffer.
                stderr=None
            )

            # Start x264 process
            x264_proc = subprocess.Popen(
                x264_cmd,
                stdin=vspipe_proc.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )

            # Allow vspipe_proc to receive SIGPIPE if x264_proc exits
            vspipe_proc.stdout.close()

            # Capture output with intelligent filtering in parallel mode
            with open(tmp_log, 'w', encoding='utf-8') as log_file:
                for line in x264_proc.stdout:
                    # Always write to log file
                    log_file.write(line)

                    # Filter console output based on mode
                    if is_parallel and not self.config.verbose_parallel:
                        # In parallel mode with filtering: filter noisy progress lines
                        if self._is_x264_progress_line(line):
                            # Check if this is the final summary
                            summary = self._extract_final_summary(line)
                            if summary:
                                final_summary = summary
                            # Skip printing progress lines to console
                            continue
                        elif self._is_important_message(line):
                            # Always print important messages
                            self.safe_print(line, end='')
                        # Skip other lines in parallel mode
                    else:
                        # Sequential mode OR verbose parallel mode: print everything (original behavior)
                        self.safe_print(line, end='')

            # Wait for processes to complete
            x264_proc.wait()
            vspipe_proc.wait()

            # Print final summary in parallel mode for clean completion message
            # (only if filtering was enabled - in verbose mode it's already printed)
            if is_parallel and not self.config.verbose_parallel and final_summary and x264_proc.returncode == 0:
                self.safe_print(f"  {final_summary}\n")

            # Clean up log file (remove progress lines)
            if not pass_num or pass_num == 2:  # Only clean log on final pass
                self._clean_log(tmp_log, final_log)
                tmp_log.unlink(missing_ok=True)

            success = x264_proc.returncode == 0

            if success and (pass_num is None or pass_num == 2):
                # Track encoded file for preview generation only once per encode
                # (single-pass encodes or pass 2 of two-pass encodes).
                with self.encoded_files_lock:
                    self.encoded_files.append(Path(str(output_path) + '.mkv'))

            return success

        except Exception as e:
            self.safe_print(f"Encoding error: {e}")
            return False

    def _clean_log(self, tmp_log: Path, final_log: Path):
        """Clean temporary log file"""
        try:
            with open(tmp_log, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()

            # Filter out progress lines
            filtered_lines = [
                line for line in lines
                if ' frames: ' not in line and 'Output ' not in line
            ]

            with open(final_log, 'w', encoding='utf-8') as f:
                f.writelines(filtered_lines)

        except Exception as e:
            self.safe_print(f"Warning: Could not clean log file: {e}")


def _run_single_encode_worker(config_dict: dict, value: float, test_num: int, total: int, encode_prefix: str) -> Tuple[bool, Optional[Path]]:
    """Worker function for parallel encoding (runs in separate process)"""
    # Recreate config from dict
    config = EncodingConfig()
    for key, val in config_dict.items():
        setattr(config, key, val)

    # Create encoder with prefix for this worker
    encoder = X264Encoder(config, encode_prefix)

    # Set parameter value and generate name
    name, output_path = _set_test_parameter_static(config, value)

    # Print header
    if config.mode == 1:
        encoder.safe_print(f"({test_num}/{total}) Encoding test with {name}\n")
    else:
        encoder.safe_print(f"({test_num}/{total}) Encoding output {output_path}.mkv\n")

    # Check if file exists and skip if not overwrite mode
    output_mkv = Path(str(output_path) + '.mkv')
    if output_mkv.exists() and not config.overwrite and config.mode == 1:
        encoder.safe_print(f"Test with {name} detected. Skipping re-encoding.\n")
        return True, output_mkv

    # Run encoding
    if config.rcm == 'crf':
        success = encoder.encode_crf(output_path)
    else:
        success = encoder.encode_bitrate(output_path)

    if not success:
        encoder.safe_print(f"Warning: Encoding failed for {name}")

    encoder.safe_print("")

    return success, output_mkv if success else None


def _set_test_parameter_static(config: EncodingConfig, value: float) -> Tuple[str, Path]:
    """Set the parameter being tested and return name and output path (static version for multiprocessing)"""
    testset = config.testset

    if testset == "crf":
        config.crf = f"{value:.1f}"
        name = f"crf {config.crf}"
    elif testset == "bitrate":
        config.bitrate = str(int(value))
        name = f"bitrate {config.bitrate}"
    elif testset == "deblock-strength":
        config.deblock = f"{int(value)}:{config.value2}"
        name = f"deblock {config.deblock}"
    elif testset == "deblock-threshold":
        config.deblock = f"{config.value1}:{int(value)}"
        name = f"deblock {config.deblock}"
    elif testset in ["deblock", "deblock_dual"]:
        config.deblock = f"{int(value)}:{int(value)}"
        name = f"deblock {config.deblock}"
    elif testset == "qcomp":
        config.qcomp = f"{value:.2f}"
        name = f"qcomp {config.qcomp}"
    elif testset == "ipratio":
        config.ipratio = f"{value:.2f}"
        name = f"ipratio {config.ipratio}"
    elif testset == "pbratio":
        config.pbratio = f"{value:.2f}"
        name = f"pbratio {config.pbratio}"
    elif testset == "ipbratio":
        config.ipratio = f"{value:.2f}"
        config.pbratio = f"{value - 0.10:.2f}"
        name = f"ipratio {config.ipratio} pbratio {config.pbratio}"
    elif testset == "aq-mode":
        config.aqmode = str(int(value))
        name = f"aq-mode {config.aqmode}"
    elif testset == "aq-strength":
        config.aqstrength = f"{value:.2f}"
        name = f"aq-strength {config.aqstrength}"
    elif testset == "psy-rdo":
        config.psyrd = f"{value:.2f}:{float(config.value2):.2f}"
        name = f"psyrd {config.psyrd}"
    elif testset == "psy-trellis":
        config.psyrd = f"{float(config.value1):.2f}:{value:.2f}"
        name = f"psyrd {config.psyrd}"
    elif testset == "mbtree":
        config.mbtree = (int(value) == 1)
        name = "mbtree" if config.mbtree else "no mbtree"
    else:
        name = f"{testset} {value}"

    # Determine output path
    if config.mode == 1:
        subfolder = config.testfolder / get_test_subfolder_name(testset)
        subfolder.mkdir(parents=True, exist_ok=True)
        filename = name.replace(":", "_").replace(" ", "_")
        output_path = subfolder / filename
    else:
        output_path = Path(config.output)

    return name, output_path


class ParameterTester:
    """Manages parameter testing across ranges"""

    def __init__(self, config: EncodingConfig, encoder: X264Encoder):
        self.config = config
        self.encoder = encoder

    def run_tests(self):
        """Run all test encodes"""
        test_jobs = self._build_test_jobs()
        total = len(test_jobs)

        # Calculate threads per encode if using parallel execution
        if self.config.parallel_encodes > 1:
            threads_per_encode = calculate_threads_per_encode(self.config.threads, self.config.parallel_encodes)
            print(f"\nParallel encoding enabled: {self.config.parallel_encodes} simultaneous encodes")
            print(f"Threads per encode: {threads_per_encode}\n")
            # Update config to use calculated threads
            self.config.threads = threads_per_encode

        # Run tests (parallel or sequential)
        if self.config.parallel_encodes > 1:
            self._run_tests_parallel(test_jobs, total)
        else:
            self._run_tests_sequential(test_jobs, total)

        # Generate preview script after all tests complete
        if self.encoder.encoded_files:
            self._generate_preview_script()

    def _build_test_jobs(self) -> List[Tuple[float, int]]:
        """Build ordered test values from range + interval, handling ascending/descending ranges."""
        step = abs(self.config.interval)
        if step <= 0:
            raise ValueError("Interval must be greater than 0")

        start = self.config.min_val
        end = self.config.max_val
        direction = 1 if end >= start else -1
        signed_step = step * direction
        tolerance = 1e-9

        test_jobs: List[Tuple[float, int]] = []
        current = start
        test_num = 1

        if direction > 0:
            while current <= end + tolerance:
                test_jobs.append((current, test_num))
                current = round(current + signed_step, 10)
                test_num += 1
        else:
            while current >= end - tolerance:
                test_jobs.append((current, test_num))
                current = round(current + signed_step, 10)
                test_num += 1

        return test_jobs

    def _run_tests_sequential(self, test_jobs: List[Tuple[float, int]], total: int):
        """Run tests sequentially (original behavior)"""
        for value, test_num in test_jobs:
            self._run_single_test(value, test_num, total)

    def _run_tests_parallel(self, test_jobs: List[Tuple[float, int]], total: int):
        """Run tests in parallel using ProcessPoolExecutor"""
        # Convert config to dict for pickling
        config_dict = vars(self.config).copy()

        # Submit all jobs to the pool
        with ProcessPoolExecutor(max_workers=self.config.parallel_encodes) as executor:
            # Create futures
            futures = {}
            for value, test_num in test_jobs:
                encode_prefix = f"[{test_num}/{total}] "
                future = executor.submit(
                    _run_single_encode_worker,
                    config_dict,
                    value,
                    test_num,
                    total,
                    encode_prefix
                )
                futures[future] = (value, test_num)

            # Collect results as they complete
            for future in as_completed(futures):
                value, test_num = futures[future]
                try:
                    success, output_file = future.result()
                    if output_file:
                        with self.encoder.encoded_files_lock:
                            self.encoder.encoded_files.append(output_file)
                except Exception as e:
                    print(f"Error in parallel encode job {test_num}: {e}")

    def _run_single_test(self, value: float, test_num: int, total: int):
        """Run a single test encode"""
        # Set parameter value and generate name
        name, output_path = _set_test_parameter_static(self.config, value)

        # Print header
        if self.config.mode == 1:
            self.encoder.safe_print(f"({test_num}/{total}) Encoding test with {name}\n")
        else:
            self.encoder.safe_print(f"({test_num}/{total}) Encoding output {output_path}.mkv\n")

        # Check if file exists and skip if not overwrite mode
        output_mkv = Path(str(output_path) + '.mkv')
        if output_mkv.exists() and not self.config.overwrite and self.config.mode == 1:
            self.encoder.safe_print(f"Test with {name} detected. Skipping re-encoding.\n")
            # Still track the file for preview generation
            with self.encoder.encoded_files_lock:
                self.encoder.encoded_files.append(output_mkv)
            return

        # Run encoding
        if self.config.rcm == 'crf':
            success = self.encoder.encode_crf(output_path)
        else:
            success = self.encoder.encode_bitrate(output_path)

        if not success:
            self.encoder.safe_print(f"Warning: Encoding failed for {name}")

        self.encoder.safe_print("")

    def _generate_preview_script(self):
        """Generate VapourSynth script for previewing all test encodes with source comparison"""
        if not self.encoder.encoded_files:
            return

        # Determine script name based on test parameters
        testset = self.config.testset
        if testset:
            script_name = f"preview_{testset}_{self.config.min_val:.1f}-{self.config.max_val:.1f}.vpy"
            script_path = self.config.testfolder / get_test_subfolder_name(testset) / script_name
        else:
            script_path = self.config.testfolder / "preview_output.vpy"

        try:
            script_path.parent.mkdir(parents=True, exist_ok=True)
            with open(script_path, 'w', encoding='utf-8') as f:
                f.write("import vapoursynth as vs\n")
                f.write("from vapoursynth import core\n\n")
                f.write("# Auto-generated preview script for test encodes with source comparison\n")
                f.write(f"# Test: {testset if testset else 'output'}\n")
                f.write(f"# Source script: {self.config.testscript}\n\n")

                # Import and execute source script
                test_script_path = str(self.config.testscript).replace("\\", "/")
                f.write("# Load source from VapourSynth script\n")
                f.write("import builtins\n")
                f.write("namespace = {'__builtins__': builtins}\n")
                f.write(f'exec(compile(open(r"{test_script_path}").read(), r"{test_script_path}", "exec"), namespace)\n')
                f.write('# Get the clip from the executed script\n')
                f.write("source = namespace.get('selections') or namespace.get('src') or namespace.get('clip')\n\n")

                # Get frame range from first encode
                first_encode = str(self.encoder.encoded_files[0]).replace("\\", "/")
                f.write("# Detect frame range from first encode\n")
                f.write(f'first_encode_temp = core.lsmas.LWLibavSource(r"{first_encode}")\n')
                f.write('encode_frames = first_encode_temp.num_frames\n\n')

                f.write("# Trim source to match encode length and add label\n")
                f.write('source_trimmed = source[:encode_frames]\n')
                f.write('source_trimmed = core.text.Text(source_trimmed, "Source")\n')
                f.write('source_trimmed.set_output(0)\n\n')

                # Load all encoded files with frame matching
                for idx, encode_file in enumerate(self.encoder.encoded_files):
                    # Get the label from filename
                    label = encode_file.stem.replace("_", " ")

                    f.write(f"# {label}\n")
                    # Use forward slashes and escape backslashes for Windows paths
                    file_path = str(encode_file).replace("\\", "/")
                    f.write(f'encode{idx} = core.lsmas.LWLibavSource(r"{file_path}")\n')
                    f.write(f'encode{idx} = core.text.Text(encode{idx}, "{label}")\n')
                    f.write(f'encode{idx}.set_output({idx + 1})\n\n')

                f.write(f"# Total outputs: {len(self.encoder.encoded_files) + 1} (source + {len(self.encoder.encoded_files)} encodes)\n")
                f.write("# Output 0: Source (trimmed to match encode length)\n")
                for idx, encode_file in enumerate(self.encoder.encoded_files):
                    label = encode_file.stem.replace("_", " ")
                    f.write(f"# Output {idx + 1}: {label}\n")
                f.write("\n# Use Tab in vspreview to switch between source and encodes\n")
                f.write("# Frame numbers will match exactly for frame-by-frame comparison\n")

            print(f"\n✓ Preview script generated: {script_path}")
            print(f"  Open in vspreview to compare source + {len(self.encoder.encoded_files)} encodes")
            print(f"  Output 0 = Source (trimmed to encode length)")
            print(f"  Outputs 1-{len(self.encoder.encoded_files)} = Test encodes")
            print(f"  Use Tab key to switch between outputs\n")

        except Exception as e:
            print(f"Warning: Could not generate preview script: {e}")


def parse_arguments() -> EncodingConfig:
    """Parse command-line arguments and return configuration"""
    parser = argparse.ArgumentParser(
        description='x264 test encoding with VapourSynth (Windows)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Test CRF from 20 to 24 with interval 2:
    python test-encodes-v3.py -t crf 20_24 2

  Test CRF with 4 parallel encodes (clean filtered output):
    python test-encodes-v3.py -t crf 19_21 0.2 -j 4

  Test CRF with parallel encodes showing full x264 output:
    python test-encodes-v3.py -t crf 19_21 0.2 -j 4 --verbose-parallel

  Test qcomp with specific bitrate:
    python test-encodes-v3.py -t qcomp 0.6_0.8 0.02 --bitrate 7000

  Test both deblock parameters together:
    python test-encodes-v3.py -t deblock_dual 0_-3 1

  Test aq-mode (tests 1, 2, 3):
    python test-encodes-v3.py -t aq-mode --qcomp 0.68 --bitrate 7000

  Output single file:
    python test-encodes-v3.py -o output.mkv --crf 20
        """
    )

    # Main options
    parser.add_argument('-t', '--test', nargs='+', help='Parameter to test with range and interval')
    parser.add_argument('-o', '--output', help='Output file path (single encode mode)')
    parser.add_argument('-ow', '--overwrite', action='store_true', help='Overwrite existing test encodes')
    parser.add_argument('-rm', '--remove', action='store_true', help='Remove test encodes before starting')
    parser.add_argument('-c', '--clean', action='store_true', help='Delete all test encodes')
    parser.add_argument('-d', '--disc', choices=['BR', 'PAL', 'NTSC'], help='Source disc type')
    parser.add_argument('--testscript', help='Path to VapourSynth script')
    parser.add_argument('--testfolder', help='Path to test output folder')
    parser.add_argument('-j', '--parallel-encodes', type=int, default=1, metavar='N',
                        help='Number of parallel encodes (default: 1). Threads will be divided among parallel jobs.')
    parser.add_argument('--verbose-parallel', action='store_true',
                        help='Show full x264 output in parallel mode (default: filtered for clean output)')

    # x264 parameters
    parser.add_argument('--preset', help='x264 preset')
    parser.add_argument('--threads', help='Number of threads')
    parser.add_argument('--level', help='x264 level')
    parser.add_argument('--b-adapt', help='B-frame adaptive strategy')
    parser.add_argument('--min-keyint', help='Minimum keyframe interval')
    parser.add_argument('--vbv-bufsize', help='VBV buffer size')
    parser.add_argument('--vbv-maxrate', help='VBV max rate')
    parser.add_argument('--rc-lookahead', help='Rate control lookahead')
    parser.add_argument('--me', help='Motion estimation method')
    parser.add_argument('--direct', help='Direct MV prediction mode')
    parser.add_argument('--subme', help='Subpixel refinement quality')
    parser.add_argument('--trellis', help='Trellis RD quantization')
    parser.add_argument('--crf', help='Constant rate factor')
    parser.add_argument('--bitrate', help='Target bitrate')
    parser.add_argument('--deblock', help='Deblocking filter')
    parser.add_argument('--qcomp', help='Quantizer compression')
    parser.add_argument('--ipratio', help='I-frame to P-frame quantizer ratio')
    parser.add_argument('--pbratio', help='P-frame to B-frame quantizer ratio')
    parser.add_argument('--aq-mode', help='Adaptive quantization mode')
    parser.add_argument('--aq-strength', help='Adaptive quantization strength')
    parser.add_argument('--merange', help='Motion estimation range')
    parser.add_argument('--psy-rd', help='Psychovisual rate-distortion')
    parser.add_argument('--bframes', help='Number of B-frames')
    parser.add_argument('--ref', help='Number of reference frames')
    parser.add_argument('--mbtree', action='store_true', help='Enable macroblock tree')
    parser.add_argument('--colormatrix', help='Color matrix')
    parser.add_argument('--colorprim', help='Color primaries')
    parser.add_argument('--sar', help='Sample aspect ratio')
    parser.add_argument('--zones', help='Zones for CRF variation')
    parser.add_argument('--chroma-qp-offset', help='Chroma QP offset')

    args, unknown = parser.parse_known_args()

    # Allow negative numeric/range tokens for -t/--test (e.g. -t deblock -3_3 1)
    if unknown:
        if args.test:
            test_tokens = [token for token in unknown if is_test_value_token(token)]
            unknown_tokens = [token for token in unknown if not is_test_value_token(token)]

            if unknown_tokens:
                parser.error("unrecognized arguments: " + " ".join(unknown_tokens))

            args.test.extend(test_tokens)
        else:
            parser.error("unrecognized arguments: " + " ".join(unknown))

    config = EncodingConfig()

    # Validate parallel_encodes
    if args.parallel_encodes < 1:
        parser.error("--parallel-encodes must be at least 1")
    config.parallel_encodes = args.parallel_encodes

    # Set verbose_parallel flag
    if args.verbose_parallel:
        config.verbose_parallel = True

    # Process test mode
    if args.test:
        config.mode = 1
        testset = args.test[0]
        config.testset = testset

        # Special cases: aq-mode and mbtree
        if testset == "aq-mode":
            config.min_val = 1
            config.max_val = 3
            config.interval = 1
        elif testset == "mbtree":
            config.min_val = 0
            config.max_val = 1
            config.interval = 1
        else:
            # Parse range
            if len(args.test) < 2:
                parser.error("Please provide range for test parameter")

            range_str = args.test[1]

            # Handle deblock/deblock_dual and psy-rd special syntax
            if testset in ["deblock", "deblock_dual", "psy-rd"]:
                if ':' in range_str:
                    if testset == "deblock_dual":
                        parser.error("deblock_dual expects range format min_max without colon")
                    parts = range_str.split(':')
                    if len(parts) != 2:
                        parser.error(f"Invalid range format for {testset}: '{range_str}'")
                    value1, value2 = parts[0], parts[1]

                    if '_' in value1 and '_' not in value2:
                        # Testing first component
                        config.testset = "deblock-strength" if testset in ["deblock", "deblock_dual"] else "psy-rdo"
                        config.min_val, config.max_val = parse_min_max_range(
                            parser,
                            value1,
                            testset,
                            allow_descending=(testset in ["deblock", "deblock_dual"])
                        )
                        try:
                            float(value2)
                        except ValueError:
                            parser.error(f"Invalid numeric value in {testset} range: '{value2}'")
                        config.value2 = value2
                    elif '_' in value2 and '_' not in value1:
                        # Testing second component
                        config.testset = "deblock-threshold" if testset in ["deblock", "deblock_dual"] else "psy-trellis"
                        config.min_val, config.max_val = parse_min_max_range(
                            parser,
                            value2,
                            testset,
                            allow_descending=(testset in ["deblock", "deblock_dual"])
                        )
                        try:
                            float(value1)
                        except ValueError:
                            parser.error(f"Invalid numeric value in {testset} range: '{value1}'")
                        config.value1 = value1
                    else:
                        parser.error("Invalid range format for " + testset)
                elif testset in ["deblock", "deblock_dual"]:
                    # Testing both deblock components together
                    config.min_val, config.max_val = parse_min_max_range(
                        parser,
                        range_str,
                        testset,
                        allow_descending=True
                    )
                else:
                    parser.error("psy-rd requires colon-separated values")
            else:
                # Standard range parsing
                config.min_val, config.max_val = parse_min_max_range(parser, range_str, testset)

            # Parse interval
            if testset in ["deblock", "deblock_dual"]:
                if len(args.test) >= 3:
                    try:
                        config.interval = abs(float(args.test[2]))
                    except ValueError:
                        parser.error(f"Invalid interval for {testset}: '{args.test[2]}'")
                else:
                    config.interval = 1.0

                if config.interval == 0:
                    parser.error("Interval must be greater than 0")
            else:
                if len(args.test) < 3:
                    parser.error("Please provide interval for test parameter")
                try:
                    config.interval = float(args.test[2])
                except ValueError:
                    parser.error(f"Invalid interval for {testset}: '{args.test[2]}'")
                if config.interval <= 0:
                    parser.error("Interval must be greater than 0")

        # Set rate control based on test type
        if testset == "crf":
            config.rcm = "crf"
        elif testset == "bitrate":
            config.rcm = "bitrate"

    # Process output mode
    if args.output:
        config.mode = 2
        config.output = args.output.replace('.mkv', '')
        config.min_val = 1
        config.max_val = 1
        config.interval = 1

    # Process options
    if args.overwrite:
        config.overwrite = True
    if args.remove:
        config.remove = True
    if args.clean:
        config.clean = True

    # Process disc type
    if args.disc:
        if args.disc == "BR":
            config.colormatrix = "bt709"
            config.colorprim = "bt709"
        elif args.disc == "PAL":
            config.colormatrix = "bt470bg"
            config.colorprim = "bt470bg"
        elif args.disc == "NTSC":
            config.colormatrix = "smpte170m"
            config.colorprim = "smpte170m"

    # Update config with all x264 parameters
    if args.testscript:
        config.testscript = Path(args.testscript)
    if args.testfolder:
        config.testfolder = Path(args.testfolder)
    if args.preset:
        config.preset = args.preset
    if args.threads:
        config.threads = args.threads
    if args.level:
        config.level = args.level
    if args.b_adapt:
        config.badapt = args.b_adapt
    if args.min_keyint:
        config.minkeyint = args.min_keyint
    if args.vbv_bufsize:
        config.vbvbufsize = args.vbv_bufsize
    if args.vbv_maxrate:
        config.vbvmaxrate = args.vbv_maxrate
    if args.rc_lookahead:
        config.rclookahead = args.rc_lookahead
    if args.me:
        config.me = args.me
    if args.direct:
        config.direct = args.direct
    if args.subme:
        config.subme = args.subme
    if args.trellis:
        config.trellis = args.trellis
    if args.crf:
        config.crf = args.crf
        config.rcm = "crf"
    if args.bitrate:
        config.bitrate = args.bitrate
        config.rcm = "bitrate"
    if args.deblock:
        config.deblock = args.deblock
    if args.qcomp:
        config.qcomp = args.qcomp
    if args.ipratio:
        config.ipratio = args.ipratio
    if args.pbratio:
        config.pbratio = args.pbratio
    if args.aq_mode:
        config.aqmode = args.aq_mode
    if args.aq_strength:
        config.aqstrength = args.aq_strength
    if args.merange:
        config.merange = args.merange
    if args.psy_rd:
        config.psyrd = args.psy_rd
    if args.bframes:
        config.bframes = args.bframes
    if args.ref:
        config.ref = args.ref
    if args.mbtree:
        config.mbtree = True
    if args.colormatrix:
        config.colormatrix = args.colormatrix
    if args.colorprim:
        config.colorprim = args.colorprim
    if args.sar:
        config.sar = args.sar
    if args.zones:
        if args.zones.startswith('f:'):
            # Load zones from file
            zone_file = Path(args.zones[2:])
            if not zone_file.exists():
                parser.error(f"Zones file not found: {zone_file}")

            zones_list = []
            try:
                with open(zone_file, 'r', encoding='utf-8') as f:
                    for line_num, line in enumerate(f, 1):
                        stripped = line.strip()
                        if not stripped or stripped.startswith('#'):
                            continue

                        parts = stripped.split()
                        if len(parts) != 3:
                            parser.error(
                                f"Invalid zones file format at line {line_num}: "
                                f"expected 'start end crf', got '{stripped}'"
                            )

                        start, end, crf = parts
                        try:
                            int(start)
                            int(end)
                            float(crf)
                        except ValueError:
                            parser.error(
                                f"Invalid zones values at line {line_num}: "
                                f"expected integer start/end and numeric crf"
                            )

                        zones_list.append(f"{start},{end},crf={crf}")
            except OSError as e:
                parser.error(f"Failed to read zones file '{zone_file}': {e}")

            if not zones_list:
                parser.error(f"Zones file '{zone_file}' does not contain any valid zones")

            config.zones = "/".join(zones_list)
        else:
            config.zones = args.zones

    if args.chroma_qp_offset:
        config.chroma_qp_offset = args.chroma_qp_offset

    return config


def check_requirements(config: EncodingConfig):
    """Check for required files and software"""
    print("")

    # Check test folder
    if not config.testfolder.exists():
        print(f"Error: Test folder {config.testfolder} not found.")
        print("Please create the folder or update the default path in the script.")
        sys.exit(1)

    # Check vspipe
    try:
        subprocess.run(["vspipe", "--version"],
                      capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Error: vspipe not found or not working.")
        print("Please check your VapourSynth installation.")
        sys.exit(1)

    # Check x264
    try:
        subprocess.run(["x264", "--version"],
                      capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Error: x264 not found or not working.")
        print("Please install x264 and add it to your PATH.")
        sys.exit(1)

    # Check test script
    if not config.testscript.exists():
        print(f"Error: VapourSynth script {config.testscript} not found.")
        print("Please update the --testscript parameter or the default path.")
        sys.exit(1)


def main():
    """Main entry point"""
    config = parse_arguments()

    # Handle clean mode
    if config.clean:
        import shutil
        try:
            for item in config.testfolder.iterdir():
                if item.is_file():
                    item.unlink()
                elif item.is_dir():
                    shutil.rmtree(item)
            print(f"The test folder has been cleaned from all test encodes.\n")
        except Exception as e:
            print(f"Error cleaning test folder: {e}")
        return

    # Check requirements
    check_requirements(config)

    # Check mode
    if config.mode == 0:
        print("No mode was chosen. Use -t for test mode or -o for output mode.\n")
        sys.exit(1)

    # Handle remove mode
    if config.remove and config.mode == 1:
        folder_name = get_test_subfolder_name(config.testset)
        testset_folder = config.testfolder / folder_name
        if testset_folder.exists():
            import shutil
            shutil.rmtree(testset_folder)
            print(f"All test encodes in {folder_name} folder have been deleted.\n")

    # Run encoding
    encoder = X264Encoder(config)
    tester = ParameterTester(config, encoder)
    tester.run_tests()


if __name__ == "__main__":
    # Required for Windows multiprocessing support
    multiprocessing.freeze_support()
    main()
