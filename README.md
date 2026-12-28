# LIAR
-- Local Inference for Ai Roleplay

![LIAR Icon](icon.svg)

A self-hostable Character.AI alternative.

# AI Usage Disclosure

Besides this project obviously being just another fancy way to interact with local LLMs, AI is heavily involved in the creation of this entire project as well.

Most of the code is written by various AI models, ranging from gemini to chatGPT to claude. As such, there's a whole lot of bullshit and the project could use a more proper rework. I have not gotten to this yet as it would take a hot minute to do such a thing, but as-is the project does work fine. I am yet to find any real bugs in the backend.

The project is led by me, and I've thoroughly tested everything myself.

This README is written by me, a human.

# Usage

To use it, first you need to install some dependencies.

This README assumes a linux system with python installed. Proper windows support is not planned but should work, and I assume it works fine as-is on mac.

To install the dependencies;
`python -m pip install fastapi uvicorn pydantic pillow requests`

You also need to have llama.cpp installed, with llama-server in your PATH.

Now, you can run `python ./` in the main directory of the repo, but you have to adjust some things first.

In the `configs` folder, there's some .json files. These are the files the project uses in order to determine how to run llama.cpp, what arguments to use, the system prompt to send (if any at all, can be set to false to use an alternative system not involving system prompts at all) and crucially, where the model to load is. By default, it assumes a directory outside the project containing the .gguf file, named "llama_models". You can change this to literally anything, it just has to point to a valid .gguf file. Also, it might crash on older low-vram GPUs due to llama.cpp kind of just getting confused with how to offload stuff, and if this happens you'll also have to adjust the -ngl parameter in the .json file until the program runs. Basically, this decides how much of the model actually runs on your GPU, with 99 usually offloading as much as it can (unless it crashes doing so). on a 3GB 1050 TI I've had success with -ngl 9 on the 12B models, so I'd recommend for all just starting with 15 and going down if that doesn't fit, and up if it does. Rinse and repeat until you have the max value that works for you.

Anyways, once you've fixed up the configs (I recommend making the models folder *inside* the repo directory, I don't because I frequently copy it across devices) you can use `python ./` in order to run the backend.

The backend also serves an old Web UI at port 8000.

This Web UI is deprecated, but still mostly works fine.

There's also an android frontend, which you can find in the releases, alongside its source code.

I very much recommend the android frontend over the webUI, mostly for one big reason; it "loads" the chats before you can actually send a message. Essentially it just sends the chat as is without your input, and lets the model generate a single token before stopping it. This effectively bypasses most prompt processing time, though what really happens is you just wait through it before writing your first message instead of after sending it. But it does make the experience feel overall faster on slow hardware.

# Current features:

I don't have a full list, though the project mostly aims for at least feature parity with common C.AI alternatives. I don't use C.AI itself anymore, so I can't confirm parity with it as well.

The main selling point here is hosting it yourself, meaning *you* get to define what you can and can't do with it. No stupid 4k context limit on a free tier. There's not even tiers. It's your damn hardware, you do what you want with it.

# Miscellaneous notes

## The To-Dos

There's a TODO.txt file in the repo.  I'll often use this to define any features I want to add in the future. A short overview of what I'm aiming to achieve with the project;

- **Mobile-based hosting**: I want to at some point be able to host the entire thing, fully locally, with a relatively recent flagship phone. My target is being able to do it with my 2022 Pixel 7 Pro.

- **Google Colab-based hosting**: As an alternative hosting method for people without high-end enough hardware for a proper experience with the project, I want to at some point be able to do hosting with Google Colab. This would also involve an import/export system so you don't lose your files when the Colab thingamabob shuts down after the time limit.

- **Flagship quality**: I want to be able to eventually match the quality you get from the common C.AI alternatives. So far, I've gotten somewhat close, though I've come to the conclusion that the 12b models I'm trying to use here just aren't enough. And I don't have the hardware to run a 24b model, so I haven't gotten there yet.

## Model testing

I've done plenty testing with different kinds of models and different configurations.

Smaller reasoning models seem the most promising for low-end hosting, but their writing style is simply subpar regardless. I've yet to find a model in the "mobile" size range (1-3b) which can actually write in the style of the "flagship" models.

MoE models are essentially useless here. While great models for, say, coding, they seem to just be handicapped completely by the use-case here. I suspect that's probably because these MoE models mostly have Experts for being "smart", involving ones specializing in coding and whatnot, resulting in it not using that many experts for the roleplay here, and as a result being glorified mobile models that don't actually fit on mobile.

Larger reasoning models are also quite promising, though that's mostly for preserving logic in the smaller "large" models, below 12b-ish.

Feel free to test any other models/fine-tunes from HuggingFace, and report results in the repo's Issues. If you find anything promising I'd love to hear about it.

## How does it actually work?

This depends on if your config has a system prompt or not.

### With a system prompt

If you do, the history llama.cpp gets is something like this;

```
<User>: system prompt
<Assistant>: <narrative_hook>first message</narrative hook>
<User>: User response
<Assistant>: Assistant response
<User>: User response
etc etc..
```

Now, you might wonder,

"Why the hell is the user saying the system prompt??"

"And what the fuck is that weird narrative hook thing for??"

Well, first off, the user saying the system prompt is my solution to certain models not supporting the system prompt.. for whatever reason. It's a bug I've stumbled into often, and this was the easiest working fix. It doesn't seem to degrade the effectiveness of the prompt anyways.

And that *weird narrative hook thing* is actually my solution to bots written with intros that aren't actually from the perspective of the character saying/doing something, such as an introduction to the world or explaining the scenario. In the early stages of the project, models often struggled with bots formatted like that, and this seemed pretty effective in solving that problem. The model is essentially told to "use this once to set the scene" and never again, and is artificially wrapped around the oldest assistant message that fits into the history.

### Without a system prompt

If you don't, the history llama.cpp gets sent is something like this;

```
<User>: I will be roleplaying as (user name): (user description)
<Assistant>: I will be roleplaying as (character name): (character description)
<User>: Let's begin the roleplay.
<Assistant>: <narrative_hook>first message</narrative hook>
<User>: User response
<Assistant>: Assistant response
<User>: User response
etc etc..
```

This does the job of the system prompt without confining the model to following any actual rules. While mostly useful for fine-tuned models, it can also work well for regular models too, especially with non-reasoning models I'd guess.

I haven't experimented much with it yet. This is mainly a way to have less context being taken up by a massive system prompt (such as curry.json in the old configs directory. Yikes.)

It might also work better for smaller models.
