letters = "zyxwvutsrqponmlkjihgfedcb"

def state(c):
    special = {"z": 65536, "y": 40, "x": 30}
    height = special.get(c, ord(c) - ord("a") + 1)
    return f"2↑↑{height:,}"

expansion = [(f"sub-{c}tom", state(c)) for c in letters]
expansion.append(("atom", "2↑↑1"))
compression = [(f"{c}tom", state(c)) for c in reversed(letters)]

for name, value in expansion + compression:
    print(name, value)
