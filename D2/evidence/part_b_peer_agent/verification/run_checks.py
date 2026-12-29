import pandas as pd
import sys

from check1 import run_check1
from check2 import run_check2


def run_czechs():
    data = pd.read_csv(sys.argv[1])

    print("\n========== B2.1 ==========")
    run_check1(data)

    print("\n========== B2.2 ==========")
    run_check2(data)

# actually execute the checks
run_czechs()