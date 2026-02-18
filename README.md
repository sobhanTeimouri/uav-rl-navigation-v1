# UAV RL Navigation (v2.2) 🚁💨

This project is a **2D UAV navigation simulator** trained using **Reinforcement Learning (PPO)** with **Stable-Baselines3**.

The UAV must reach a goal position while avoiding static and moving obstacles.  
In this version, the environment includes **moving obstacles** and **wind disturbance**, making the navigation problem more realistic and challenging.

---

## ✨ Features (v2.2)

✅ 2D continuous UAV control (acceleration-based actions)  
✅ PPO training using Stable-Baselines3  
✅ Random goal generation per episode  
✅ Random obstacle generation per episode  
✅ **Moving obstacles** with wall-bounce physics  
✅ **Wind simulation** affecting UAV movement  
✅ Reward shaping for goal reaching and safe navigation  
✅ Collision detection and obstacle proximity penalty  
✅ Pygame demo visualization  
✅ Wind direction visualization (arrow + numeric values)

---

## 📌 Environment Details

- **World Size:** 10x10  
- **Action Space:** Continuous `[ax, ay]`  
- **Max Steps per Episode:** 500  
- **Obstacles:** Moving circular obstacles with random speed and direction  
- **Wind:** Random constant wind vector per episode  

---

## 🧠 Observation Space (12D)

The agent observes:

