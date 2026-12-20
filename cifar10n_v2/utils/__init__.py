# Local reviewed modules take precedence; resolve missing original helpers only.
import os
from pathlib import Path
project = os.environ.get('PROJECT')
if project:
    original = Path(project).resolve() / 'utils'
    if original.is_dir():
        __path__.append(str(original))
