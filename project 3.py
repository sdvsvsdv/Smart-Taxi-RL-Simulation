import random

GRID_SIZE = 2
LOCATIONS = [(0,0), (0,1), (1,0), (1,1)]


ACTIONS = ['PICK', 'DROP', 'N', 'S', 'E', 'W']


REWARD_MOVE = -1           
REWARD_DROP = 10           
REWARD_WRONG_ACTION = -5   
GAMMA = 0.9                

def get_all_states():
    """
    State = (taxi_row, taxi_col, passenger_status)
    Total states < 36 [cite: 63]
    """
    states = []
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            for status in range(9):
                states.append((r, c, status))
    return states

def is_in_taxi(status):
    return status >= 5

def get_dest_from_status(status):
    if status < 5: return None
    return LOCATIONS[status - 5]

def get_transitions(state, action):
    """
    Returns list of (probability, next_state, reward).
    Logic follows [cite: 67, 68, 69]
    """
    taxi_r, taxi_c, status = state
    transitions = []
    
    if action in ['N', 'S', 'E', 'W']:
        new_r, new_c = taxi_r, taxi_c
        if action == 'N': new_r = max(0, taxi_r - 1)
        if action == 'S': new_r = min(GRID_SIZE - 1, taxi_r + 1)
        if action == 'E': new_c = min(GRID_SIZE - 1, taxi_c + 1)
        if action == 'W': new_c = max(0, taxi_c - 1)
        
        transitions.append((1.0, (new_r, new_c, status), REWARD_MOVE))

    elif action == 'PICK':
        current_loc_index = -1
        if (taxi_r, taxi_c) in LOCATIONS:
            current_loc_index = LOCATIONS.index((taxi_r, taxi_c))
            
        if status == current_loc_index + 1:
            possible_dests = [i for i in range(4) if i != current_loc_index]
            prob = 1.0 / len(possible_dests)
            
            for dest_idx in possible_dests:
                new_status = 5 + dest_idx
                transitions.append((prob, (taxi_r, taxi_c, new_status), REWARD_MOVE))
        else:
            transitions.append((1.0, state, REWARD_WRONG_ACTION))

    elif action == 'DROP':
        if is_in_taxi(status):
            dest_loc = get_dest_from_status(status)
            if (taxi_r, taxi_c) == dest_loc:
                transitions.append((1.0, (taxi_r, taxi_c, 0), REWARD_DROP))
            else:
                transitions.append((1.0, state, REWARD_WRONG_ACTION))
        else:
            transitions.append((1.0, state, REWARD_WRONG_ACTION))
            
    return transitions

def solve_mdp():
    states = get_all_states()
    V = {s: 0 for s in states}
    Policy = {s: 'N' for s in states}
    
    print("Starting Value Iteration...")
    
    for i in range(100):
        delta = 0
        for s in states:
            old_v = V[s]
            best_action_value = -float('inf')
            best_action = None
            
            for a in ACTIONS:
                transitions = get_transitions(s, a)
                action_value = 0
                for prob, next_s, r in transitions:
                    action_value += prob * (r + GAMMA * V[next_s])
                
                if action_value > best_action_value:
                    best_action_value = action_value
                    best_action = a
            
            V[s] = best_action_value
            Policy[s] = best_action
            delta = max(delta, abs(old_v - V[s]))
            
        if delta < 0.001:
            print(f"Converged after {i} iterations.")
            break
    return Policy

def play_game(policy):
    
    taxi_pos = (0,0)
    passenger_loc = (0,1)  
    passenger_dest = (1,0) 

    current_state = (taxi_pos[0], taxi_pos[1], 2)
    
    print("\n--- Simulation (One Request) ---")
    print(f"Taxi Start: {taxi_pos}, Passenger At: {passenger_loc}, Dest: {passenger_dest}")

    for step in range(20):
        r, c, status = current_state
        action = policy[current_state]
        
        status_str = "Waiting" if status < 5 else "In Taxi"
        if status == 0: status_str = "Done"
        
        print(f"Step {step}: Loc={(r,c)}, {status_str} -> Action: {action}")
        
        if action == 'DROP' and status == 7:
            if (r,c) == get_dest_from_status(status):
                print(f">>> Delivered! Reward: {REWARD_DROP}")
                break

        
        if action == 'PICK' and (r,c) == passenger_loc:
            
            current_state = (r, c, 7) 
            print(">>> Picked up passenger.")
        else:
            transitions = get_transitions(current_state, action)
            _, next_s, _ = transitions[0] 
            current_state = next_s

if __name__ == "__main__":
    policy = solve_mdp()
    play_game(policy)