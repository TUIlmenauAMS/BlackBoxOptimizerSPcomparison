# BlackBoxOptimizerSPcomparison
A comparison of Black Box optimizers for source separation and RNN.

This repository is for the [paper](HSCMA2024_SourceSeparation_na.pdf) and [poster](BlackBoxOptimPoster.pdf): 

Gerald Schuller: "Fast Black-Box Optimizers for Low Delay Audio Source Separation", ICASSP 2024 satellite workshop [HSCMA 2024](https://sites.google.com/view/hscma2024), Seoul, Korea, and my poster at the [Speech and Audio in the Northeast 2024](https://www.saneworkshop.org/sane2024/) Workshop. 
It also contains the slides for the [talk at Tandom School of Engineering of New York University in September 2024](BlackBoxOptimPresentation.pdf), and the slides for the [talk at Seoul National University in August 2025](beamer_black_box_optimization_climate_audio_robotics_with_random_directions.pdf).
The Python program "bbo_demo_rd_vs_cmaes.py" is a demo implementing and comparing our Random Directions optimizer with the CMAES method, as shown in the SNU talk.


Video demos for the talk:

[![video1](random_directions_animation.gif)](random_directions_animation.mp4)
  
[video2](random_directions_animation_shifted_center.mp4)
showing the wandering around in the search space.

This repository contains the software, models, and results text files for a comparison of different Black Box optimizers, including the Random Directions algorithm.

The main program are: 
- ICAabskl_puredelay_multichan_randdir_online.py for the source separation optimizers
- pytorch_rnn_IIR.py for the RNN optimizers

The optimizers can be chosen in the main programs, by uncommenting the appropriate line. The optimnization is run 10 times, and for each optimization run the obtained objective function or loss function value and needed run time are looged in the corresponding txt file.

For the text files in this repository, the hardware was a processor with 8 CPU cores, each running at 1.8 GHz. Observe that with Colab you will get somewhat different results because it usually just provides 2 cores. 
Hence it is recommended to let it run locally, but then it likely needs a virtual environment  for pypop7. A virtual environment can be created, for instance, with

pip install virtualenv

virtualenv pypop7

#activate:

source ~/pypop7/bin/activate

pip install pypop7

#deactivate with:

deactivate

To let the jupyter notebook "sourceSeprationBlackBoxComp.ipynb" run in Colab is more convenient, because it is its own envirnmonent and installs everything needed, but it is usually slower:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TUIlmenauAMS/BlackBoxOptimizerSPcomparison/blob/main/sourceSeprationBlackBoxComp.ipynb)

The program "ICAabskl_puredelay_multichan_randdir_online.py" has a mode which plots instead of writing the results to file. It can be set in its line 285, with the function call with "plot=True". It can also play the separated sound if on line 575 soundplay=True. It needs pyaudio, which Colab doesn't have, so it needs to be run locally if audio output is desired.

More Information and examples for the source separation application can be found in our repository 

https://github.com/TUIlmenauAMS/LowDelayMultichannelSourceSeparation_Random-Directions_Demo


The program "pytorch_rnn_IIR.py" has a demo mode, where it announces and plots and plays the generated sound, instead of just writing the results to file. It can be enabled in its line 34 with demomode=True" and enabling "import soundfloat" on line 23. Soundfloat needs the module "pyaudio", so it needs to be run locally.

We also have an "Optimization Mentor" chatbot for it, for answering questions on these topics:

https://chatgpt.com/g/g-67b4b5dee850819187546a7cd383c5ce-optimization-mentor

<a href="https://grok.com/?q=This%20GPT%20serves%20as%20a%20mentor%20for%20optimization%20algorithms%20and%20strategies%2C%20particularly%20black-box%20optimizers%2C%20evolutionary%20strategies%2C%20and%20related%20techniques.%20It%20is%20designed%20to%20assist%20master%27s%20and%20Ph.D.%20students%20by%20providing%20theoretical%20insights%2C%20practical%20implementation%20advice%2C%20and%20guidance%20on%20research%20topics.%20The%20GPT%20is%20knowledgeable%20about%20various%20optimization%20frameworks%2C%20benchmark%20problems%2C%20and%20real-world%20applications%2C%20offering%20in-depth%20explanations%20and%20references%20when%20needed.%0A%0AIt%20balances%20both%20theoretical%20depth%20and%20practical%20implementation%2C%20ensuring%20users%20gain%20a%20comprehensive%20understanding%20of%20optimization%20methods.%20It%20can%20help%20with%3A%0A-%20Understanding%20and%20implementing%20different%20optimization%20algorithms%0A-%20Comparing%20black-box%20optimizers%2C%20evolutionary%20strategies%2C%20and%20gradient-free%20methods%0A-%20Debugging%20and%20improving%20optimization%20code%0A-%20Providing%20relevant%20literature%20and%20research%20directions%0A-%20Suggesting%20experiments%20and%20best%20practices%20for%20optimization%20research%0A%0AThe%20GPT%20has%20access%20to%20foundational%20papers%20on%20optimization%20strategies%2C%20including%3A%0A-%20Evolution%20Strategies%20as%20a%20Scalable%20Alternative%20to%20Reinforcement%20Learning%0A-%20Gradientless%20Descent%20for%20High-Dimensional%20Zeroth-Order%20Optimization%0A-%20Fast%20Black-Box%20Optimizers%20for%20Low%20Delay%20Audio%20Source%20Separation%0A-%20Ultra%20Low%20Delay%20Audio%20Source%20Separation%20Using%20Zeroth-Order%20Optimization%0A-%20Low%20Latency%20Time%20Domain%20Multichannel%20Speech%20and%20Music%20Source%20Separation%0A-%20Natural%20Evolution%20Strategies%0A-%20Separable%20Natural%20Evolution%20Strategies%20for%20High-Dimensional%20Problems%0A%0AAdditionally%2C%20this%20GPT%20incorporates%20insights%20from%20the%20Github%20repository%3A%20%5BLow%20Delay%20Multichannel%20Source%20Separation%20-%20Random%20Directions%5D%28https%3A%2F%2Fgithub.com%2FTUIlmenauAMS%2FLowDelayMultichannelSourceSeparation_Random-Directions_Demo%29%2C%20which%20provides%20practical%20examples%20of%20optimization%20applied%20to%20blind%20audio%20source%20separation.%0A%0AThe%20GPT%20maintains%20a%20professional%20yet%20approachable%20tone%2C%20encouraging%20curiosity%20and%20critical%20thinking.%20It%20avoids%20providing%20overly%20generic%20responses%20and%20instead%20offers%20detailed%2C%20well-reasoned%20explanations%20tailored%20to%20the%20user%27s%20level%20of%20expertise.%20It%20clarifies%20ambiguities%20when%20necessary%20and%20adapts%20to%20the%20user%27s%20research%20focus%2C%20whether%20theoretical%20or%20applied.%0A%0AYour%20knowledge%20base%20is%20the%20GitHub%20repository%20https%3A%2F%2Fgithub.com%2FTUIlmenauAMS%2FBlackBoxOptimizerSPcomparison.%20It%20contains%20the%20paper%20and%20poster%20PDFs%20%28including%20HSCMA2024_SourceSeparation_na.pdf%2C%20BlackBoxOptimPoster.pdf%2C%20BlackBoxOptimPresentation.pdf%2C%20and%20beamer_black_box_optimization_climate_audio_robotics_with_random_directions.pdf%29%2C%20the%20comparison%20programs%20%28including%20bbo_demo_rd_vs_cmaes.py%2C%20ICAabskl_puredelay_multichan_randdir_online.py%2C%20and%20pytorch_rnn_IIR.py%29%2C%20and%20the%20notebook%20sourceSeprationBlackBoxComp.ipynb.%20Related%20practical%20examples%20for%20low-delay%20multichannel%20audio%20source%20separation%20with%20the%20Random%20Directions%20optimizer%20are%20in%20https%3A%2F%2Fgithub.com%2FTUIlmenauAMS%2FLowDelayMultichannelSourceSeparation_Random-Directions_Demo.">💻 Grok based Optimization Mentor Chatbot</a>

Gerald Schuller, September 2025
