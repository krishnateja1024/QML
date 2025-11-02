!pip install qiskit qiskit-aer matplotlib
from qiskit import QuantumCircuit
from qiskit_aer import Aer
from qiskit.visualization import plot_histogram
import matplotlib.pyplot as plt
def cnot_circuit(input_state):
 """
 Creates and simulates a CNOT circuit for a given input
state.
 Args:
 input_state (str): '00', '01', '10', or '11'
 """
 qc = QuantumCircuit(2, 2) # 2 qubits, 2 classical bits
 # Prepare input state
 if input_state[0] == '1':
  qc.x(0) # Set q0 to |1⟩
 if input_state[1] == '1':
  qc.x(1) # Set q1 to |1⟩
 # Apply CNOT (q0=control, q1=target)
 qc.cx(0, 1)
 # Measure qubits
 qc.measure([0, 1], [0, 1])
 # Simulate
 simulator = Aer.get_backend('qasm_simulator')
 result = simulator.run(qc, shots=1000).result()
 counts = result.get_counts(qc)
 # Plot results
 print(f"\nCNOT Gate Test | Input: |{input_state}⟩")
 print("Circuit Diagram:")
 print(qc.draw(output='text'))
 plot_histogram(counts)
 plt.show()
# Test all possible inputs
for state in ['00', '01', '10', '11']:
 cnot_circuit(state)