Warehouse Fleet Lab

Multi-Robot Warehouse Coordination and Simulation

Overview

Warehouse Fleet Lab is an interactive simulation platform designed to study multi-robot coordination, task allocation, path planning, safety, energy management, and communication reliability in a dynamic warehouse environment.

The platform allows users to configure warehouse scenarios, test different robot coordination strategies, simulate operational challenges, and compare system performance through experiments and analytics.

The project focuses on evaluating how different coordination approaches affect warehouse robot efficiency, safety, energy consumption, and task completion.

Key Features

1. Interactive Warehouse Simulation

- Interactive warehouse environment with shelves, walls, floors and warehouse stations.
- Multiple autonomous robots operating simultaneously.
- Simulated human workers within the warehouse.
- Configurable robot count, worker count and order demand.
- Dynamic warehouse scenarios for testing robot behaviour.

2. Robot Coordination Strategies

The simulation supports multiple coordination approaches:

- Centralized Coordination: A centralized approach for managing robot tasks and coordination.
- Decentralized Rule-Based Coordination: Robots make decisions using predefined coordination rules.
- Decentralized Q-Learning Coordination: Robots utilize learned decision-making policies for coordination.

Additional functionality includes:

- Task allocation and task claiming.
- Independent robot decision-making.
- Robot-to-robot communication simulation.
- Route conflict detection.
- Robot waiting, yielding and replanning.

3. Navigation and Motion Control

The simulation incorporates navigation and movement-related mechanisms:

- Route planning and pathfinding.
- Continuous robot movement simulation.
- PID-based speed control.
- Encoder-based movement feedback simulation.
- Odometry and position estimation.
- IMU-based correction simulation.
- Simulated ultrasonic sensors.
- Sensor noise and sensor failure scenarios.
- Speed, acceleration and braking control.

4. Safety and Obstacle Handling

The platform incorporates safety-related simulation features:

- Human safety zones.
- Automatic robot slow-down behaviour.
- Safety-stop functionality.
- Obstacle and route-conflict handling.
- Near-miss monitoring.
- Collision monitoring.

5. Battery and Charging Management

Energy management features include:

- Battery-level monitoring.
- Simulated battery consumption.
- Low-battery protection.
- Battery-aware task allocation.
- Wireless charging pad simulation.
- Predictive charging strategies.
- Charging efficiency and power configuration.

6. Communication Reliability Simulation

The simulation allows communication-related operating conditions to be configured and evaluated:

- Wireless communication simulation.
- Communication latency configuration.
- Packet-loss simulation.
- Communication range limitations.
- Network outage simulation.
- Communication failure responses, including local-control fallback, hold-position behaviour and motor-stop responses.

7. Monitoring and Performance Analytics

The platform provides monitoring and analysis capabilities for:

- Individual robot performance.
- Robot-pair relationship inspection.
- Robot event monitoring.
- Task completion tracking.
- Energy consumption analysis.
- Order completion-time analysis.
- Collision and safety analysis.
- Communication performance analysis.
- Robot performance comparison.

8. Experimental Evaluation

The simulation supports structured experiments for evaluating different warehouse operating strategies:

- Centralized versus decentralized coordination.
- Rule-based versus Q-learning coordination.
- Battery-aware versus non-battery-aware task allocation.
- Predictive versus reactive charging.
- Communication failure scenarios.
- Repeated experiments using different random seeds.
- Statistical analysis and confidence intervals.

9. Data Export and Reporting

Experimental results can be exported and analysed through:

- CSV data export.
- Downloadable HTML experiment reports.
- Performance comparison and experimental analysis.

10. Physical Rover Measurement Comparison

The platform includes a facility to enter physical rover measurements and compare them against simulation metrics, supporting comparison and calibration of selected simulation parameters.

This facility does not represent a live hardware connection.

Reinforcement Learning

The simulation includes a decentralized Q-learning-based coordination approach.

Q-learning is a reinforcement learning algorithm that learns action-selection strategies by evaluating the rewards associated with different states and actions.

Within the simulation, learned policies can be evaluated against other coordination strategies to study their effect on warehouse operations.

The experimental framework supports comparative evaluation of learned and predefined coordination approaches.

Experimental Metrics

The simulation supports the evaluation of warehouse fleet performance using metrics such as:

- Task and order completion.
- Order completion time.
- Energy consumption.
- Robot performance.
- Collision and safety events.
- Communication performance.
- Coordination performance.

These metrics help analyse trade-offs between efficiency, safety, energy usage and coordination strategies.

Project Scope and Limitations

Warehouse Fleet Lab is primarily a simulation and experimental evaluation platform.

The following features represent simulated mechanisms rather than verified live hardware integrations:

- Simulated ultrasonic sensing.
- Simulated wireless communication and network failures.
- Simulated charging systems.
- Simulated fleet coordination.
- Simulated navigation and motion feedback.

Physical rover measurements may be entered for comparison and calibration, but the platform does not establish live autonomous control of the physical rovers or direct integration with the Warehouse Management System.

Research Objective

The objective of Warehouse Fleet Lab is to provide a configurable experimental environment for studying multi-robot warehouse coordination and evaluating the impact of decision-making strategies, navigation, safety, energy management and communication reliability on warehouse fleet performance.

---

Project: Warehouse Fleet Lab
Domain: Robotics | Multi-Agent Systems | Reinforcement Learning | Warehouse Automation
Focus: Multi-Robot Coordination, Simulation and Experimental Evaluation
