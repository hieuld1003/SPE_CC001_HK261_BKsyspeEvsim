
"""
Theoretical calculations of:
    - Erlang B: M/M/c/c blocking probability
    - Erlang C: M/M/c waiting probability
    - M/M/c/K blocking probability
"""

from math import factorial, fsum
from typing import Union

Number = Union[int, float]

def _validate_inputs(
    arrival_rate: Number,
    service_rate: Number,
    servers: int
) -> None:
    """Validate the input parameters"""
    if not isinstance(arrival_rate, Number):
        raise TypeError("arrival_rate must be a number")

    if not isinstance(service_rate, Number):
        raise TypeError("service_rate must be a number")
    
    if not isinstance(servers, int):
        raise TypeError("servers must be an integer")

    if arrival_rate < 0:
        raise ValueError("arrival_rate must be non-negative")

    if service_rate <= 0:
        raise ValueError("service_rate must be positive")

    if servers <= 0:
        raise ValueError("servers must be a positive integer")

def erlang_b_mmcc_blocking_probability(
    arrival_rate: Number,
    service_rate: Number,
    servers: int,
) -> float:
    """
    Calculate the Erlang B blocking probability in an M/M/c/c queue
    """
    # Validate the input parameters
    _validate_inputs(arrival_rate, service_rate, servers)

    # Offered traffic: arrival rate / service rate
    offered_traffic = arrival_rate / service_rate

    # Numerator: A^c / c!
    numerator = offered_traffic**servers / factorial(servers)

    # Denominator: Sum from n = 0 to c of A^n / n!
    denominator = fsum(
        offered_traffic**n / factorial(n)
        for n in range(servers + 1)
    )

    # Blocking probability
    blocking_probability = numerator / denominator

    return blocking_probability

def erlang_c_mmc_waiting_probability(
    arrival_rate: Number,
    service_rate: Number,
    servers: int,
) -> float:
    """
    Calculate the Erlang C waiting probability in an M/M/c queue
    """
    # Validate the input parameters
    _validate_inputs(arrival_rate, service_rate, servers)

    # Offered traffic: arrival rate / service rate
    offered_traffic = arrival_rate / service_rate

    # To make sure the M/M/c queue is finite (stable),
    # Erlang C requires offered traffic to be less than number of servers,
    # or equivalently, the arrival rate must be less than servers * service_rate
    if offered_traffic >= servers:
        raise ValueError(
            "The M/M/c system is unstable: arrival_rate must be "
            "less than servers * service_rate"
        )

    # Nominator: (A^c / c!) * (c / (c - A)).
    nominator = (
        offered_traffic**servers / factorial(servers)
    ) * (
        servers / (servers - offered_traffic)
    )

    # Denominator: Sum from k = 0 to c-1 of A^k / k! + Nominator
    denominator = (
        fsum(
            offered_traffic**n / factorial(n)
            for n in range(servers)
        )
        + nominator
    )

    return nominator / denominator

def mmck_blocking_probability(
    arrival_rate: float,
    service_rate: float,
    servers: int,
    capacity: int,
) -> float:
    """
    Calculate the blocking probability of an M/M/c/K queue
    """
    # Validate the input parameters
    _validate_inputs(arrival_rate, service_rate, servers)

    # Validate the input capacity parameter
    if not isinstance(capacity, int):
        raise TypeError("capacity must be an integer")

    if capacity <= 0:
        raise ValueError("capacity must be a positive integer")

    if capacity < servers:
        raise ValueError("capacity must be greater than or equal to servers")

    # Offered traffic: arrival rate / service rate
    offered_traffic = arrival_rate / service_rate

    # First sum: Sum from n = 0 to c - 1 of A^n / n!
    first_sum = fsum(
        offered_traffic**n / factorial(n)
        for n in range(servers)
    )

    # Second sum: Sum from n = c to K of A^n / (c! * c^(n - c))
    second_sum = fsum(
        offered_traffic**n / (factorial(servers) * servers**(n - servers))
        for n in range(servers, capacity + 1)
    )

    # Denominator of the blocking probability formula
    denominator = first_sum + second_sum

    # Nominator: A^K / (c! * c^(K - c))
    nominator = (
        offered_traffic**capacity
        / (factorial(servers) * servers**(capacity - servers))
    )

    return nominator / denominator

if __name__ == "__main__":
    # Random test cases

    # Dev3 test cases
    probability = mmck_blocking_probability(1.8, 1.0, 2, 4)
    print(f"P = {probability:.6f}")
    probability = mmck_blocking_probability(1.8, 1.0, 2, 12)
    print(f"P = {probability:.6f}")
    probability = mmck_blocking_probability(3.6, 1.0, 4, 6)
    print(f"P = {probability:.6f}")
    probability = mmck_blocking_probability(3.6, 1.0, 4, 14)
    print(f"P = {probability:.6f}")

    # 23 test cases for M/M/1, M/M/1/K, M/M/n/n, M/M/c, and M/M/c/K
    # Set to 1 to print and write results to a text file,
    # or set to 0 to print only to the terminal,
    # or set to any other value (such as -1) to not print or write results
    write_results_to_file = -1

    if write_results_to_file == 1:
        with open("erlangbcmmck_results.txt", "w", encoding="utf-8") as results_file:
            def print_result(message: str) -> None:
                """Print a result to the terminal and save it to the text file."""
                print(message)
                results_file.write(message + "\n")
            
            # M/M/1: S01 -> S03
            probability = erlang_c_mmc_waiting_probability(0.3, 1.0, 1)
            print_result(f"S01. M/M/1   (lambda=0.3, mu=1.0, c=1      ): P_wait  = {probability:.6f}")

            probability = erlang_c_mmc_waiting_probability(0.6, 1.0, 1)
            print_result(f"S02. M/M/1   (lambda=0.6, mu=1.0, c=1      ): P_wait  = {probability:.6f}")

            probability = erlang_c_mmc_waiting_probability(0.9, 1.0, 1)
            print_result(f"S03. M/M/1   (lambda=0.9, mu=1.0, c=1      ): P_wait  = {probability:.6f}")

            # M/M/1/K: S04 -> S07
            probability = mmck_blocking_probability(0.6, 1.0, 1, 5)
            print_result(f"S04. M/M/1/K (lambda=0.6, mu=1.0, c=1, K=5 ): P_block = {probability:.6f}")

            probability = mmck_blocking_probability(1.2, 1.0, 1, 5)
            print_result(f"S05. M/M/1/K (lambda=1.2, mu=1.0, c=1, K=5 ): P_block = {probability:.6f}")

            probability = mmck_blocking_probability(0.6, 1.0, 1, 20)
            print_result(f"S06. M/M/1/K (lambda=0.6, mu=1.0, c=1, K=20): P_block = {probability:.6f}")

            probability = mmck_blocking_probability(1.2, 1.0, 1, 20)
            print_result(f"S07. M/M/1/K (lambda=1.2, mu=1.0, c=1, K=20): P_block = {probability:.6f}")

            # M/M/n/n: S11 -> S14
            probability = erlang_b_mmcc_blocking_probability(1.0, 1.0, 2)
            print_result(f"S11. M/M/n/n (lambda=1.0, mu=1.0, c=2, K=2 ): P_block = {probability:.6f}")

            probability = erlang_b_mmcc_blocking_probability(3.0, 1.0, 2)
            print_result(f"S12. M/M/n/n (lambda=3.0, mu=1.0, c=2, K=2 ): P_block = {probability:.6f}")

            probability = erlang_b_mmcc_blocking_probability(1.0, 1.0, 4)
            print_result(f"S13. M/M/n/n (lambda=1.0, mu=1.0, c=4, K=4 ): P_block = {probability:.6f}")

            probability = erlang_b_mmcc_blocking_probability(3.0, 1.0, 4)
            print_result(f"S14. M/M/n/n (lambda=3.0, mu=1.0, c=4, K=4 ): P_block = {probability:.6f}")

            # M/M/c: S15 -> S18
            probability = erlang_c_mmc_waiting_probability(1.2, 1.0, 2)
            print_result(f"S15. M/M/c   (lambda=1.2, mu=1.0, c=2      ): P_wait  = {probability:.6f}")

            probability = erlang_c_mmc_waiting_probability(1.8, 1.0, 2)
            print_result(f"S16. M/M/c   (lambda=1.8, mu=1.0, c=2      ): P_wait  = {probability:.6f}")

            probability = erlang_c_mmc_waiting_probability(2.4, 1.0, 4)
            print_result(f"S17. M/M/c   (lambda=2.4, mu=1.0, c=4      ): P_wait  = {probability:.6f}")

            probability = erlang_c_mmc_waiting_probability(3.6, 1.0, 4)
            print_result(f"S18. M/M/c   (lambda=3.6, mu=1.0, c=4      ): P_wait  = {probability:.6f}")

            # M/M/c/K: S19 -> S20
            probability = mmck_blocking_probability(1.2, 1.0, 2, 4)
            print_result(f"S19. M/M/c/K (lambda=1.2, mu=1.0, c=2, K=4 ): P_block = {probability:.6f}")

            probability = mmck_blocking_probability(2.4, 1.0, 2, 4)
            print_result(f"S20. M/M/c/K (lambda=2.4, mu=1.0, c=2, K=4 ): P_block = {probability:.6f}")

            probability = mmck_blocking_probability(1.2, 1.0, 2, 12)
            print_result(f"S21. M/M/c/K (lambda=1.2, mu=1.0, c=2, K=12): P_block = {probability:.6f}")

            probability = mmck_blocking_probability(2.4, 1.0, 2, 12)
            print_result(f"S22. M/M/c/K (lambda=2.4, mu=1.0, c=2, K=12): P_block = {probability:.6f}")

            probability = mmck_blocking_probability(2.4, 1.0, 4, 6)
            print_result(f"S23. M/M/c/K (lambda=2.4, mu=1.0, c=4, K=6 ): P_block = {probability:.6f}")

            probability = mmck_blocking_probability(4.8, 1.0, 4, 6)
            print_result(f"S24. M/M/c/K (lambda=4.8, mu=1.0, c=4, K=6 ): P_block = {probability:.6f}")

            probability = mmck_blocking_probability(2.4, 1.0, 4, 14)
            print_result(f"S25. M/M/c/K (lambda=2.4, mu=1.0, c=4, K=14): P_block = {probability:.6f}")

            probability = mmck_blocking_probability(4.8, 1.0, 4, 14)
            print_result(f"S26. M/M/c/K (lambda=4.8, mu=1.0, c=4, K=14): P_block = {probability:.6f}")
    elif write_results_to_file == 0:
        # M/M/1: S01 -> S03
        probability = erlang_c_mmc_waiting_probability(0.3, 1.0, 1)
        print(f"S01. M/M/1   (lambda=0.3, mu=1.0, c=1      ): P_wait  = {probability:.6f}")

        probability = erlang_c_mmc_waiting_probability(0.6, 1.0, 1)
        print(f"S02. M/M/1   (lambda=0.6, mu=1.0, c=1      ): P_wait  = {probability:.6f}")

        probability = erlang_c_mmc_waiting_probability(0.9, 1.0, 1)
        print(f"S03. M/M/1   (lambda=0.9, mu=1.0, c=1      ): P_wait  = {probability:.6f}")

        # M/M/1/K: S04 -> S07
        probability = mmck_blocking_probability(0.6, 1.0, 1, 5)
        print(f"S04. M/M/1/K (lambda=0.6, mu=1.0, c=1, K=5 ): P_block = {probability:.6f}")

        probability = mmck_blocking_probability(1.2, 1.0, 1, 5)
        print(f"S05. M/M/1/K (lambda=1.2, mu=1.0, c=1, K=5 ): P_block = {probability:.6f}")

        probability = mmck_blocking_probability(0.6, 1.0, 1, 20)
        print(f"S06. M/M/1/K (lambda=0.6, mu=1.0, c=1, K=20): P_block = {probability:.6f}")

        probability = mmck_blocking_probability(1.2, 1.0, 1, 20)
        print(f"S07. M/M/1/K (lambda=1.2, mu=1.0, c=1, K=20): P_block = {probability:.6f}")

        # M/M/n/n: S11 -> S14
        probability = erlang_b_mmcc_blocking_probability(1.0, 1.0, 2)
        print(f"S11. M/M/n/n (lambda=1.0, mu=1.0, c=2      ): P_block = {probability:.6f}")

        probability = erlang_b_mmcc_blocking_probability(3.0, 1.0, 2)
        print(f"S12. M/M/n/n (lambda=3.0, mu=1.0, c=2      ): P_block = {probability:.6f}")

        probability = erlang_b_mmcc_blocking_probability(1.0, 1.0, 4)
        print(f"S13. M/M/n/n (lambda=1.0, mu=1.0, c=4      ): P_block = {probability:.6f}")

        probability = erlang_b_mmcc_blocking_probability(3.0, 1.0, 4)
        print(f"S14. M/M/n/n (lambda=3.0, mu=1.0, c=4      ): P_block = {probability:.6f}")

        # M/M/c: S15 -> S18
        probability = erlang_c_mmc_waiting_probability(1.2, 1.0, 2)
        print(f"S15. M/M/c   (lambda=1.2, mu=1.0, c=2      ): P_wait  = {probability:.6f}")

        probability = erlang_c_mmc_waiting_probability(1.8, 1.0, 2)
        print(f"S16. M/M/c   (lambda=1.8, mu=1.0, c=2      ): P_wait  = {probability:.6f}")

        probability = erlang_c_mmc_waiting_probability(2.4, 1.0, 4)
        print(f"S17. M/M/c   (lambda=2.4, mu=1.0, c=4      ): P_wait  = {probability:.6f}")

        probability = erlang_c_mmc_waiting_probability(3.6, 1.0, 4)
        print(f"S18. M/M/c   (lambda=3.6, mu=1.0, c=4      ): P_wait  = {probability:.6f}")

        # M/M/c/K: S19 -> S20
        probability = mmck_blocking_probability(1.2, 1.0, 2, 4)
        print(f"S19. M/M/c/K (lambda=1.2, mu=1.0, c=2, K=4 ): P_block = {probability:.6f}")

        probability = mmck_blocking_probability(2.4, 1.0, 2, 4)
        print(f"S20. M/M/c/K (lambda=2.4, mu=1.0, c=2, K=4 ): P_block = {probability:.6f}")

        probability = mmck_blocking_probability(1.2, 1.0, 2, 12)
        print(f"S21. M/M/c/K (lambda=1.2, mu=1.0, c=2, K=12): P_block = {probability:.6f}")

        probability = mmck_blocking_probability(2.4, 1.0, 2, 12)
        print(f"S22. M/M/c/K (lambda=2.4, mu=1.0, c=2, K=12): P_block = {probability:.6f}")

        probability = mmck_blocking_probability(2.4, 1.0, 4, 6)
        print(f"S23. M/M/c/K (lambda=2.4, mu=1.0, c=4, K=6 ): P_block = {probability:.6f}")

        probability = mmck_blocking_probability(4.8, 1.0, 4, 6)
        print(f"S24. M/M/c/K (lambda=4.8, mu=1.0, c=4, K=6 ): P_block = {probability:.6f}")

        probability = mmck_blocking_probability(2.4, 1.0, 4, 14)
        print(f"S25. M/M/c/K (lambda=2.4, mu=1.0, c=4, K=14): P_block = {probability:.6f}")

        probability = mmck_blocking_probability(4.8, 1.0, 4, 14)
        print(f"S26. M/M/c/K (lambda=4.8, mu=1.0, c=4, K=14): P_block = {probability:.6f}")
