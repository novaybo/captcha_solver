Project helper scripts for libdevice handling

- setup_libdevice.sh: Detects system libdevice.10.bc and creates a project-local symlink `./libdevice.10.bc` (non-system change).
- run_training.sh: Exports XLA_FLAGS to point to the project directory (if `./libdevice.10.bc` exists) and runs `python3 main.py`.

Usage:
1. Run `scripts/setup_libdevice.sh` to create the symlink if possible.
2. Run `scripts/run_training.sh` to start training with the correct XLA_FLAGS.

Note: These scripts avoid modifying system configuration files and keep changes contained to the project.
