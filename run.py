import concurrent.futures
import subprocess
import os
from os import path
import json

num_processes = 2

params = [
    {
        "folder": "cramped_room_base",
        "name": "cramped_room_base",
        "args": {},
        "env": "cramped_room"
    },
    {
        "folder": "coordination_ring_base",
        "name": "coordination_ring_base",
        "args": {},
        "env": "coordination_ring"
    },
    {
        "folder": "counter_circuit_o_1order_base",
        "name": "counter_circuit_o_1order_base",
        "args": {},
        "env": "counter_circuit_o_1order"
    },

    {
        "folder": "cramped_room_assignment",
        "name": "cramped_room_assignment",
        "args": {
            "credit_type": "assignment"
        },
        "env": "cramped_room"
    },
    {
        "folder": "coordination_ring_assignment",
        "name": "coordination_ring_assignment",
        "args": {
            "credit_type": "assignment"
        },
        "env": "coordination_ring"
    },
    {
        "folder": "counter_circuit_o_1order_assignment",
        "name": "counter_circuit_o_1order_assignment",
        "args": {
            "credit_type": "assignment"
        },
        "env": "counter_circuit_o_1order"
    },

    {
        "folder": "cramped_room_split",
        "name": "cramped_room_split",
        "args": {
            "credit_type": "split"
        },
        "env": "cramped_room"
    },
    {
        "folder": "coordination_ring_split",
        "name": "coordination_ring_split",
        "args": {
            "credit_type": "split"
        },
        "env": "coordination_ring"
    },
    {
        "folder": "counter_circuit_o_1order_split",
        "name": "counter_circuit_o_1order_split",
        "args": {
            "credit_type": "split"
        },
        "env": "counter_circuit_o_1order"
    },

    {
        "folder": "cramped_room_decay",
        "name": "cramped_room_decay",
        "args": {
            "credit_type": "decay"
        },
        "env": "cramped_room"
    },
    {
        "folder": "coordination_ring_decay",
        "name": "coordination_ring_decay",
        "args": {
            "credit_type": "decay"
        },
        "env": "coordination_ring"
    },
    {
        "folder": "counter_circuit_o_1order_decay",
        "name": "counter_circuit_o_1order_decay",
        "args": {
            "credit_type": "decay"
        },
        "env": "counter_circuit_o_1order"
    }
]

def run_script(args):
    log = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), args[0], args[1] + ".txt"), "w")
    subprocess.run(['python', path.join(os.path.dirname(os.path.abspath(__file__)), 'train.py')] + args, stdout=log, stderr=subprocess.STDOUT)


with concurrent.futures.ThreadPoolExecutor(max_workers=num_processes) as executor:
    futures = []
    for i in range(len(params)):
        if not os.path.exists(path.join(os.path.dirname(os.path.abspath(__file__)), params[i]["folder"])):
            os.makedirs(path.join(os.path.dirname(os.path.abspath(__file__)), params[i]["folder"]))
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), params[i]["folder"], params[i]["name"] + "_params.json"), 'w') as f:
            json.dump(params[i], f)
        args = [params[i]["folder"], params[i]["name"]]
        future = executor.submit(run_script, args)
        futures.append(future)
        
        if len(futures) >= num_processes:
            concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
            futures = [f for f in futures if not f.done()]