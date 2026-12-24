'''
this is for creating the centerline path by manually driving and recording it
'''

import time
import math
import argparse
import numpy as np
from trackmania_rl.tmi_interaction.bng_interface import VehicleInterface

TIME_LIMIT_SECS = 180
ACTION_PER_STEP = 20

def main():
    parser = argparse.ArgumentParser(description="description")
    parser.add_argument("-p", "--port", type=int, default=8478, help="help")
    args = parser.parse_args()

    port = args.port
    vehicle = VehicleInterface(port)

    positions = []
    for _ in range(TIME_LIMIT_SECS * ACTION_PER_STEP):
        state = vehicle.get_state()
        sim_time = state["sim_time"]
        position = state["position"]
     
        print(sim_time, position)
        positions.append(np.array(position))

        vehicle.step_complete()
    
    path = np.stack(positions, axis=0)
    np.save("auto_raw.npy", path)

if __name__ == "__main__":
    main()