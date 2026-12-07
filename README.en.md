<div align="center">

<img src="assets/banner.jpg" alt="tulpa — more than a program" width="100%" />

<h3>An AI companion that lives on your desktop.<br />Not an AI that waits for your commands, but a TA who keeps you company: sees, hears, remembers, thinks and acts.</h3>

<p>
  <a href="https://github.com/ymybxx/tulpa/releases"><img alt="Download" src="https://img.shields.io/badge/Download-Releases-74B4F4?style=for-the-badge" /></a>
  <img alt="macOS 12.3+ (Apple silicon)" src="https://img.shields.io/badge/macOS-12.3%2B%20·%20Apple%20silicon-1D3557?style=for-the-badge&logo=apple&logoColor=white" />
  <img alt="Windows 11" src="https://img.shields.io/badge/Windows-11%20·%2064--bit-1D3557?style=for-the-badge&logo=windows11&logoColor=white" />
  <img alt="Status: Beta" src="https://img.shields.io/badge/Status-Beta-F7C548?style=for-the-badge" />
</p>

<p>
  <a href="README.md">中文</a> · <b>English</b>
</p>

<p>
  <a href="#remembers-you-longmemeval-94">Long-term memory</a> ·
  <a href="#any-live2d-model-live-expressions">Any Live2D model</a> ·
  <a href="#real-companionship">Real companionship</a> ·
  <a href="#quick-start">Quick start</a>
</p>

</div>

<br />

Most AI desktop pets are a character plus a chat box. tulpa is different in three ways:

1. **It remembers, and thinks in stages.** Something you mentioned weeks ago is still there, with the day you said it. It answers right away, then recalls more when it needs to and carries on.
2. **Any Live2D model comes alive.** Import your own model; AI works out its parameters and sets up expressions and motion. Change its outfit with one sentence.
3. **Companionship that goes deep.** It sees your screen and hears what your computer plays, keeps thinking while you ignore it, speaks up on its own, and gets things done in the middle of a normal chat.

> tulpa is built for Chinese speakers first. The app has an English interface; some screenshots below show Chinese text.

## Remembers you: LongMemEval 94%

<p align="center"><img src="assets/memory.jpg" alt="LongMemEval 94%, layered memory" width="100%" /></p>

tulpa ships a **layered memory system** designed for companion AI. It scores **94% on LongMemEval**, a benchmark for long-term conversational memory.

- **Layers, not a pile of chat logs**: raw conversation, facts, recent state, long-term impressions, people and links between them. TA remembers what you said, what you have been busy with lately, and what you are to each other.
- **Grounded**: every memory traces back to the words that were actually said, so guesses are never stored as facts.
- **Talk first, recall second**: TA does not wait for memory work to finish before answering; when it needs to remember something, it picks up and continues naturally.
- **You are in charge**: see what TA remembers at any time, and ask TA to forget anything.

## Any Live2D model, live expressions

<p align="center"><img src="assets/models.jpg" alt="Import any Live2D model" width="100%" /></p>

**Import any Live2D model you like and TA gets real expressions as it speaks.** For every sentence, the decision model works out how the brows, eyes, mouth, head and body should move; lip sync follows the voice in real time. Models that come with VTube Studio settings keep their author's parameter mapping.

<table>
<tr>
<td width="40%" align="center"><img src="assets/expression.webp" alt="Live expressions while speaking" width="100%" /><br /><sub>Happy, angry, dismissive, surprised: expressions follow what is being said, within one reply</sub></td>
<td width="60%" align="center"><img src="assets/editor.jpg" alt="Speech expression editor" width="100%" /><br /><sub>Tune how much each part moves, or add parts of your own</sub></td>
</tr>
</table>

### AI outfits

<p align="center"><img src="assets/outfit.jpg" alt="AI outfit before and after" width="100%" /></p>

Describe the look you want in one sentence and change several parts at once. AI only repaints colours and patterns; the model's shapes and motion stay exactly the same, so it is ready to use straight away.

## Real companionship

**Driven by the Jev decision model.** TA can see your screen, hear what your computer is playing, and has thoughts of its own; Jev keeps deciding whether now is the moment to speak and what to say. TA is not waiting for your question; it is actually there with you.

<p align="center"><img src="assets/scene-watch.jpg" alt="Watching a video together" width="100%" /></p>

<p align="center"><img src="assets/scene-study.jpg" alt="Studying together" width="100%" /></p>

<sub>The two images above are composites: TA's lines are taken word for word from real runs; the desktop and windows were laid out afterwards.</sub>

### Things get done while you chat

<p align="center"><img src="assets/chat.jpg" alt="Tools used naturally in chat" width="100%" /></p>

Ask "will it be sunny at West Lake?" and TA looks it up, then keeps chatting. Web search, smart-home control and handing a task to an Agent are part of normal conversation: **no mode switching, no commands.**

## What else it does

- **Voice conversation**: call TA by name to talk, interrupt mid-sentence at any time, and optionally have it listen to your voice only.
- **Your choice of voice**: cloud voices, or voices that run entirely on your computer.
- **One character, many looks**: name, personality, your relationship, voice and memory belong to the character; looks can be swapped any time, each with its own settings.
- **Connect your tools**: Home Assistant, an Agent (Hermes), web search; TA can tell you when a Codex task finishes.

## Quick start

1. Download the installer for your system from [Releases](https://github.com/ymybxx/tulpa/releases).
   - **macOS**: notarized by Apple. Open the DMG and drag tulpa into Applications.
   - **Windows**: if you see "Windows protected your PC", click "More info › Run anyway".
2. Follow the setup for a few minutes: pick a look, name TA and choose a personality, add a chat model (any OpenAI-compatible service), then choose a voice.
3. Connect a decision model (Jev or Alibaba Cloud Bailian) to unlock live expressions and better-timed companionship.

Installed copies update themselves from GitHub Releases.

> **About cost**: tulpa is free. The AI services it uses bill your own accounts. With real-time companionship on, TA keeps perceiving and thinking, so it uses noticeably more tokens than plain chat; you can turn it off in Settings at any time.

| System | Requirements |
| --- | --- |
| macOS | 12.3 or later, Apple silicon (M series) |
| Windows | Windows 11, 64-bit |

## Privacy

- Memories, chat history and all settings stay **on your own computer**.
- API keys are stored locally and sent only to the service they belong to, never through our servers.
- Screen, computer audio and microphone can each be switched off; related content is sent to the AI services you configured only when needed.

## FAQ

<details>
<summary><b>Can I use my own Live2D model?</b></summary>
<br />
Yes. Import a Live2D Cubism model; please make sure you have the right to use it.
</details>

<details>
<summary><b>Does it run on Intel Macs?</b></summary>
<br />
Only Apple silicon builds are available for now.
</details>

<details>
<summary><b>Why does Windows say "Windows protected your PC"?</b></summary>
<br />
The Windows build is not code-signed yet; allow it as described in Quick start. The macOS build is notarized by Apple and opens directly.
</details>

## Run from source

tulpa has two parts: `desktop/pet` is the Electron desktop app (Live2D, chat, settings, native audio and screen helpers), and `src/fish_memory` is the Python service it starts on your computer (memory, voice, companionship decisions).

```bash
git clone https://github.com/ymybxx/tulpa.git
cd tulpa
uv sync --extra voice --dev
cd desktop/pet
npm ci
npm run dev        # Windows: npm run dev:win
```

You need Python 3.11 with [uv](https://docs.astral.sh/uv/) and Node.js 18+; macOS also needs the Xcode Command Line Tools. Tests, packaging and code layout are described in [CONTRIBUTING.md](CONTRIBUTING.md) and [desktop/pet/README.md](desktop/pet/README.md).

## License

tulpa's source code is released under the [AGPL-3.0](LICENSE) license: you may use, modify and share it, but if you distribute a modified version or offer it as a network service, you must publish the complete source under the same license. To use tulpa in a closed-source product, contact us through [Issues](https://github.com/ymybxx/tulpa/issues) for a commercial license. Versions 0.1.6 and earlier were released under the MIT license.

These parts are not covered by AGPL-3.0 and keep their own licenses:

- `desktop/pet/vendor/cubism-web-framework`: Live2D Open Software License.
- Live2D Cubism Core and the official sample model Mao: not in this repository; downloaded at packaging time and distributed with the installers under Live2D's terms.
- Voice models bundled with the installers, and models downloaded on first use.

See [THIRD_PARTY_NOTICES.md](desktop/pet/THIRD_PARTY_NOTICES.md).

## Feedback

Found a problem or have an idea? Tell us in [Issues](https://github.com/ymybxx/tulpa/issues). If you like tulpa, a ⭐ helps a lot.

## Thanks

- [Live2D Cubism SDK](https://www.live2d.com/): model rendering and animation; Hiyori, Haru, Ren, Miara and Mao in the demos are official Live2D sample models
- The model "空" was created by Bilibili creator 逐尾鲨
- [VTube Studio](https://denchisoft.com/): its face parameter conventions were used as a reference
- Demo footage: *Big Buck Bunny* © Blender Foundation (CC BY 3.0); Wikipedia's "Pythagorean theorem" article (CC BY-SA 4.0)

<div align="center">
<br />
<sub>✦ A TA of your own, for everyone ✦</sub>
</div>
