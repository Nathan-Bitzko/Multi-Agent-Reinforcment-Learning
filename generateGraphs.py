import os
import json
import pandas as pd
import re
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.size'] = 14

# directories = ["cramped_room_decay", "counter_circuit_o_1order_split", "coordination_ring_split", "cramped_room_split", "counter_circuit_o_1order_assignment", "coordination_ring_assignment", "cramped_room_assignment", "cramped_room_base", "coordination_ring_base", "counter_circuit_o_1order_base"]
directories = {
    "shared": {
        "cramped room": "cramped_room_base",
        "coordinated ring": "coordination_ring_base",
        "counter circuit": "counter_circuit_o_1order_base"
    },
    "full assignment": {
        "cramped room": "cramped_room_assignment",
        "coordinated ring": "coordination_ring_assignment",
        "counter circuit": "counter_circuit_o_1order_assignment"
    },
    "split": {
        "cramped room": "cramped_room_split",
        "coordinated ring": "coordination_ring_split",
        "counter circuit": "counter_circuit_o_1order_split"
    }
}
smooth = 50

for type in directories:
    reward_type = directories[type]
    test = {}
    for room in reward_type:
        Rs = {
            "shaped" : [],
            "sparse": []
        }
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), reward_type[room], reward_type[room] + ".json")
        data = None
        with open(path, 'r') as file:
            data = json.load(file)
        Rs["shaped"] = data["shaped"]
        Rs["sparse"] = data["sparse"]
        test[room] = sorted(data["s_over_100"])


        df = pd.DataFrame(data=Rs)
        df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), reward_type[room], "ep_rewards.csv"))

        if smooth != None:
            df = df.rolling(window=smooth).mean()

        df.plot()
        plt.title('training rewards per episode')
        plt.xlabel('episode')
        plt.ylabel('reward', labelpad=0)
        plt.legend()
        plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), reward_type[room], "ep_results.png"))
        # plt.show()
        plt.close()

    df = pd.DataFrame(data=test)
    df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), type + ".csv"))

    df.plot()
    plt.title('100 runs')
    plt.xlabel('episode')
    plt.ylabel('reward', labelpad=0)
    plt.legend()
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), type + ".png"))
    # plt.show()
    plt.close()
