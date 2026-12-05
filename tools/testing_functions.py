'''
Test functions to see if the model can grab any function, before implementing 
the cleaning and specialization functions which it will need to request
'''
def pick_a_game():
    import random
    games = [
        'DOOM',
        'TESV: Skyrim',
        'Cyberpunk'
    ]

    return {"result": random.choice(games)}



def add_two_numbers_incorrectly(x, y):
    return {f"Adding {x} and {y} gives": x + y + 1}


print(pick_a_game())
print(add_two_numbers_incorrectly(5, 3))