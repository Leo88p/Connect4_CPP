# AlphaZero implementation for Connect 4
This is an implementation of AlphaZero for Connect 4 on C++. Training process was optimized for GTX 1650. Project also includes python bindings for convinient testing of models using python.
## Credits
[Pascal Pons](https://github.com/PascalPons/connect4) for optimized connect4 game model and perfect solver.   
[Deep Reinforcement Learning Hands On](https://github.com/PacktPublishing/Deep-Reinforcement-Learning-Hands-On-Third-Edition/tree/main/Chapter20) for python implementation of AlphaGo.
## Dependencies
* libtorch 2.9.1+cu130
* NVIDIA CUDA Toolkit 13.1
* Python 3.11
## How to set up
For Windows
```powershell
cd cpp
cmake -B build -G "Ninja Multi-Config" -DLIBTORCH_DIR="path/to/libtorch" -DPython_EXECUTABLE="path/to/python311"
cmake --build build --config Release
cd ../python
.\venv\Scripts\Activate.ps1
pip install . --extra-index-url https://download.pytorch.org/whl/cu130 --config-setting=cmake.define.LIBTORCH_DIR="path/to/libtorch" --config-setting=cmake.define.Python_EXECUTABLE="path/to/python311"
deactivate
```
## Throughput analysis
<img width="1080" height="780" alt="Figure_1_eng" src="https://github.com/user-attachments/assets/07f7c4ae-b8f5-4644-895e-c852c4e11a8b" />

## Results
<img width="1200" height="700" alt="Figure_2_eng" src="https://github.com/user-attachments/assets/70caa4d0-3809-4df5-a0a8-ad79ffc040aa" />
