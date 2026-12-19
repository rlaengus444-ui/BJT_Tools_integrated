"""Run the vendored upstream SEM tests using the same isolated interpreter as Studio."""
from pathlib import Path
import os
import sys
import subprocess

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

if __name__ == '__main__':
    if sys.argv[1:] == ['--child']:
        import sem_session
        sem_session.setup()
        import unittest
        tests = unittest.defaultTestLoader.discover(str(BASE / 'sem_checks'))
        result = unittest.TextTestRunner(verbosity=2).run(tests)
        sys.exit(0 if result.wasSuccessful() and result.testsRun else 1)
    import studio_sem
    sys.exit(subprocess.call([str(studio_sem.interpreter()), '-B', '-I', '-X', 'utf8',
                              str(Path(__file__).resolve()), '--child'], cwd=BASE, env=studio_sem.clean_env()))
