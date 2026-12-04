"""Check local dependencies and show useful setup errors."""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    print('Python:', sys.version.split()[0])
    print('SUMO_HOME:', os.environ.get('SUMO_HOME', '(unset)'))
    print('sumo binary:', shutil.which('sumo') or '(not found)')
    home = os.environ.get('SUMO_HOME')
    if not home or not Path(home).is_dir():
        raise SystemExit('ERROR: SUMO_HOME must point to your SUMO installation folder')
    if not shutil.which('sumo'):
        raise SystemExit('ERROR: add SUMO_HOME\\bin to PATH')
    subprocess.run(['sumo', '--version'], check=True)
    for name in ('gymnasium', 'stable_baselines3', 'sumo_rl', 'traci'):
        try:
            mod = __import__(name)
        except Exception as ex:
            raise SystemExit(f'ERROR: importing {name}: {ex}') from ex
        print('Imported:', name, getattr(mod, '__version__', 'ok'))
    repo = Path(__file__).parent / 'sumo-rl'
    if not (repo / 'sumo_rl' / 'nets' / '2way-single-intersection' / 'single-intersection.net.xml').exists():
        raise SystemExit('ERROR: clone LucasAlegre/sumo-rl into ./sumo-rl first')
    print('SUCCESS: local SUMO / SUMO-RL setup looks ready.')


if __name__ == '__main__':
    main()
