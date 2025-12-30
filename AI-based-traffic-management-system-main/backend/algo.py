import numpy as np
from typing import List, Dict

class TrafficOptimizer:
    """
    Improved traffic signal optimization based on Webster's method
    and queue theory principles.
    """
    
    def __init__(self, cycle_time: int = 120, lost_time_per_phase: int = 3):
        """
        Args:
            cycle_time: Total cycle time in seconds
            lost_time_per_phase: Time lost during yellow/all-red (per phase)
        """
        self.cycle_time = cycle_time
        self.lost_time_per_phase = lost_time_per_phase
        self.saturation_flow = 1800  # vehicles per hour per lane (typical value)
        
    def calculate_delay(self, green_time: float, arrival_rate: float, 
                       saturation_flow: float, cycle_time: float) -> float:
        """
        Webster's delay formula for signalized intersections.
        
        Args:
            green_time: Green time for this phase (seconds)
            arrival_rate: Vehicle arrival rate (vehicles/second)
            saturation_flow: Maximum flow rate (vehicles/second)
            cycle_time: Total cycle time (seconds)
            
        Returns:
            Average delay per vehicle (seconds)
        """
        # Flow ratio (demand vs capacity)
        y = (arrival_rate * cycle_time) / (saturation_flow * green_time)
        
        # Prevent over-saturation
        if y >= 1.0:
            return float('inf')  # Unstable condition
        
        # Webster's formula
        C = cycle_time
        g = green_time
        q = arrival_rate
        s = saturation_flow
        
        # Uniform delay
        d1 = (C * (1 - g/C)**2) / (2 * (1 - y))
        
        # Random delay (overflow)
        d2 = (q**2) / (2 * s * (1 - y))
        
        return d1 + d2
    
    def estimate_arrival_rate(self, car_count: float, video_duration: float = 60) -> float:
        """
        Estimate vehicle arrival rate from car count.
        
        Args:
            car_count: Number of cars detected in video
            video_duration: Duration of video in seconds
            
        Returns:
            Arrival rate in vehicles per second
        """
        # Convert to vehicles per second
        # Add small constant to avoid zero
        return max(car_count / video_duration, 0.01)
    
    def optimize_webster(self, car_counts: List[float]) -> Dict[str, Dict[str, float]]:
        """
        Webster's optimal signal timing method.
        
        This is a proven traffic engineering method that minimizes
        total intersection delay.
        
        Args:
            car_counts: List of 4 car counts from video analysis
            
        Returns:
            Dictionary with optimized green times
        """
        num_phases = len(car_counts)
        
        # Convert car counts to arrival rates (vehicles/second)
        arrival_rates = [self.estimate_arrival_rate(count) for count in car_counts]
        
        # Calculate critical flow ratios
        saturation_flow_rate = self.saturation_flow / 3600  # Convert to vehicles/second
        flow_ratios = [rate / saturation_flow_rate for rate in arrival_rates]
        
        # Total lost time in cycle
        total_lost_time = num_phases * self.lost_time_per_phase
        
        # Effective green time available
        effective_cycle = self.cycle_time - total_lost_time
        
        # Sum of critical flow ratios
        Y = sum(flow_ratios)
        
        # Check if system is feasible
        if Y >= 0.9:  # Leave 10% safety margin
            # System is over-saturated, distribute time proportionally
            green_times = [
                (ratio / Y) * effective_cycle 
                for ratio in flow_ratios
            ]
        else:
            # Webster's formula for optimal green times
            green_times = [
                (ratio / Y) * effective_cycle 
                for ratio in flow_ratios
            ]
        
        # Ensure minimum green time (safety requirement)
        min_green = 10
        max_green = 60
        green_times = [max(min_green, min(max_green, gt)) for gt in green_times]
        
        # Normalize to fit cycle time
        total_green = sum(green_times)
        if total_green > effective_cycle:
            scale_factor = effective_cycle / total_green
            green_times = [gt * scale_factor for gt in green_times]
        
        # Calculate expected delays for reporting
        delays = [
            self.calculate_delay(
                green_times[i], 
                arrival_rates[i],
                saturation_flow_rate,
                self.cycle_time
            )
            for i in range(num_phases)
        ]
        
        # Return results
        return {
            "L1": {
                "green": int(round(green_times[0])),
                "cars": car_counts[0],
                "expected_delay": round(delays[0], 2)
            },
            "L2": {
                "green": int(round(green_times[1])),
                "cars": car_counts[1],
                "expected_delay": round(delays[1], 2)
            },
            "L3": {
                "green": int(round(green_times[2])),
                "cars": car_counts[2],
                "expected_delay": round(delays[2], 2)
            },
            "L4": {
                "green": int(round(green_times[3])),
                "cars": car_counts[3],
                "expected_delay": round(delays[3], 2)
            },
            "total_cycle_time": self.cycle_time,
            "method": "Webster's Method"
        }


def optimize_traffic(car_counts: List[float]) -> Dict:
    """
    Main optimization function to replace the genetic algorithm.
    
    Args:
        car_counts: List of 4 car counts from videos
        
    Returns:
        Optimized signal timings
    """
    # Ensure we have valid inputs
    car_counts = [max(1.0, float(c)) for c in car_counts]
    
    # Create optimizer and run
    optimizer = TrafficOptimizer(cycle_time=120, lost_time_per_phase=3)
    result = optimizer.optimize_webster(car_counts)
    
    return result


# Example usage and comparison
if __name__ == "__main__":
    # Test case: moderate traffic on all approaches
    test_counts = [15, 20, 10, 12]
    
    print("Test Car Counts:", test_counts)
    print("\n" + "="*60)
    
    result = optimize_traffic(test_counts)
    
    print("\nOptimized Signal Timings:")
    print("="*60)
    for light, data in result.items():
        if light.startswith('L'):
            print(f"\n{light} (Direction):")
            print(f"  Green Time: {data['green']} seconds")
            print(f"  Cars Detected: {data['cars']}")
            print(f"  Expected Delay: {data['expected_delay']} seconds")
    
    print(f"\nTotal Cycle Time: {result['total_cycle_time']} seconds")
    print(f"Method: {result['method']}")