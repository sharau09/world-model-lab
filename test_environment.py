from environments.factory.simulator import FactoryEnvironment


env = FactoryEnvironment()

print("\nINITIAL STATE")
print(env.reset())

print("\nSIMULATION")

for i in range(10):

    state = env.step()

    print(state)