use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;

const SAMPLE_RATE: f32 = 44100.0;
const TWO_PI: f32 = 2.0 * PI;

/// ADSR Envelope Generator
#[derive(Clone, Copy)]
struct Envelope {
    attack: f32,  // seconds
    decay: f32,   // seconds
    sustain: f32, // level 0.0-1.0
    release: f32, // seconds
}

impl Default for Envelope {
    fn default() -> Self {
        Self {
            attack: 0.01,
            decay: 0.1,
            sustain: 0.7,
            release: 0.3,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum EnvelopeStage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

struct EnvelopeState {
    stage: EnvelopeStage,
    level: f32,
    envelope: Envelope,
}

impl EnvelopeState {
    fn new(envelope: Envelope) -> Self {
        Self {
            stage: EnvelopeStage::Idle,
            level: 0.0,
            envelope,
        }
    }

    fn trigger(&mut self) {
        self.stage = EnvelopeStage::Attack;
    }

    fn release(&mut self) {
        if self.stage != EnvelopeStage::Idle {
            self.stage = EnvelopeStage::Release;
        }
    }

    fn process(&mut self) -> f32 {
        match self.stage {
            EnvelopeStage::Idle => {
                self.level = 0.0;
            }
            EnvelopeStage::Attack => {
                let rate = 1.0 / (self.envelope.attack * SAMPLE_RATE);
                self.level += rate;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = EnvelopeStage::Decay;
                }
            }
            EnvelopeStage::Decay => {
                let rate = (1.0 - self.envelope.sustain) / (self.envelope.decay * SAMPLE_RATE);
                self.level -= rate;
                if self.level <= self.envelope.sustain {
                    self.level = self.envelope.sustain;
                    self.stage = EnvelopeStage::Sustain;
                }
            }
            EnvelopeStage::Sustain => {
                self.level = self.envelope.sustain;
            }
            EnvelopeStage::Release => {
                let rate = self.envelope.sustain / (self.envelope.release * SAMPLE_RATE);
                self.level -= rate;
                if self.level <= 0.0 {
                    self.level = 0.0;
                    self.stage = EnvelopeStage::Idle;
                }
            }
        }

        self.level
    }

    fn is_active(&self) -> bool {
        self.stage != EnvelopeStage::Idle
    }
}

/// FM Operator - an oscillator with its own envelope
struct Operator {
    phase: f32,
    frequency: f32,
    ratio: f32,      // frequency ratio relative to base frequency
    level: f32,      // output level / modulation index
    envelope_state: EnvelopeState,
}

impl Operator {
    fn new(ratio: f32, level: f32, envelope: Envelope) -> Self {
        Self {
            phase: 0.0,
            frequency: 440.0,
            ratio,
            level,
            envelope_state: EnvelopeState::new(envelope),
        }
    }

    fn set_frequency(&mut self, freq: f32) {
        self.frequency = freq;
    }

    fn trigger(&mut self) {
        self.phase = 0.0;
        self.envelope_state.trigger();
    }

    fn release(&mut self) {
        self.envelope_state.release();
    }

    /// Process with phase modulation input, returns output sample
    fn process(&mut self, phase_mod: f32) -> f32 {
        let env = self.envelope_state.process();
        let freq = self.frequency * self.ratio;
        let phase_increment = freq / SAMPLE_RATE;

        let output = (self.phase * TWO_PI + phase_mod).sin() * self.level * env;

        self.phase += phase_increment;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }

        output
    }

    fn is_active(&self) -> bool {
        self.envelope_state.is_active()
    }
}

/// 2-Operator FM Voice (Modulator -> Carrier)
struct FmVoice {
    carrier: Operator,
    modulator: Operator,
    feedback: f32,
    last_output: f32,
}

impl FmVoice {
    fn new() -> Self {
        // Classic DX7-style electric piano sound
        let carrier_env = Envelope {
            attack: 0.005,
            decay: 0.3,
            sustain: 0.4,
            release: 0.5,
        };

        let mod_env = Envelope {
            attack: 0.001,
            decay: 0.2,
            sustain: 0.2,
            release: 0.3,
        };

        Self {
            carrier: Operator::new(1.0, 1.0, carrier_env),    // ratio 1:1, full level
            modulator: Operator::new(2.0, 3.0, mod_env),      // ratio 2:1, mod index 3
            feedback: 0.0,
            last_output: 0.0,
        }
    }

    fn note_on(&mut self, frequency: f32) {
        self.carrier.set_frequency(frequency);
        self.modulator.set_frequency(frequency);
        self.carrier.trigger();
        self.modulator.trigger();
    }

    fn note_off(&mut self) {
        self.carrier.release();
        self.modulator.release();
    }

    fn process(&mut self) -> f32 {
        // Modulator with optional feedback
        let mod_input = self.last_output * self.feedback;
        let mod_output = self.modulator.process(mod_input);

        // Carrier modulated by modulator
        let output = self.carrier.process(mod_output * TWO_PI);
        self.last_output = output;

        output
    }

    fn is_active(&self) -> bool {
        self.carrier.is_active()
    }
}

/// Polyphonic FM Synthesizer
struct FmSynth {
    voices: Vec<FmVoice>,
    voice_notes: Vec<Option<u8>>, // which note each voice is playing
}

impl FmSynth {
    fn new(num_voices: usize) -> Self {
        Self {
            voices: (0..num_voices).map(|_| FmVoice::new()).collect(),
            voice_notes: vec![None; num_voices],
        }
    }

    fn note_on(&mut self, note: u8) {
        let frequency = 440.0 * 2.0_f32.powf((note as f32 - 69.0) / 12.0);

        // Find a free voice or steal the oldest
        let voice_idx = self
            .voice_notes
            .iter()
            .position(|n| n.is_none())
            .unwrap_or(0);

        self.voices[voice_idx].note_on(frequency);
        self.voice_notes[voice_idx] = Some(note);
    }

    fn note_off(&mut self, note: u8) {
        if let Some(idx) = self.voice_notes.iter().position(|n| *n == Some(note)) {
            self.voices[idx].note_off();
            // Note: don't clear voice_notes until voice is fully released
        }
    }

    fn process(&mut self) -> f32 {
        let mut output = 0.0;

        for (i, voice) in self.voices.iter_mut().enumerate() {
            output += voice.process();

            // Clear note assignment when voice becomes inactive
            if !voice.is_active() && self.voice_notes[i].is_some() {
                self.voice_notes[i] = None;
            }
        }

        // Mix down and soft clip
        output *= 0.3;
        output.tanh()
    }
}

fn midi_note_from_key(key: KeyCode) -> Option<u8> {
    // Map keyboard to piano keys (starting at middle C = 60)
    match key {
        // Lower row: C3 to B3
        KeyCode::Char('z') => Some(48), // C3
        KeyCode::Char('s') => Some(49), // C#3
        KeyCode::Char('x') => Some(50), // D3
        KeyCode::Char('d') => Some(51), // D#3
        KeyCode::Char('c') => Some(52), // E3
        KeyCode::Char('v') => Some(53), // F3
        KeyCode::Char('g') => Some(54), // F#3
        KeyCode::Char('b') => Some(55), // G3
        KeyCode::Char('h') => Some(56), // G#3
        KeyCode::Char('n') => Some(57), // A3
        KeyCode::Char('j') => Some(58), // A#3
        KeyCode::Char('m') => Some(59), // B3

        // Upper row: C4 to E5
        KeyCode::Char('q') => Some(60), // C4 (middle C)
        KeyCode::Char('2') => Some(61), // C#4
        KeyCode::Char('w') => Some(62), // D4
        KeyCode::Char('3') => Some(63), // D#4
        KeyCode::Char('e') => Some(64), // E4
        KeyCode::Char('r') => Some(65), // F4
        KeyCode::Char('5') => Some(66), // F#4
        KeyCode::Char('t') => Some(67), // G4
        KeyCode::Char('6') => Some(68), // G#4
        KeyCode::Char('y') => Some(69), // A4 (440 Hz)
        KeyCode::Char('7') => Some(70), // A#4
        KeyCode::Char('u') => Some(71), // B4
        KeyCode::Char('i') => Some(72), // C5
        KeyCode::Char('9') => Some(73), // C#5
        KeyCode::Char('o') => Some(74), // D5
        KeyCode::Char('0') => Some(75), // D#5
        KeyCode::Char('p') => Some(76), // E5

        _ => None,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("FM Synthesizer");
    println!("==============");
    println!();
    println!("Play notes using your keyboard:");
    println!("  Upper row (q-p): C4 to E5  (with 2,3,5,6,7,9,0 for black keys)");
    println!("  Lower row (z-m): C3 to B3  (with s,d,g,h,j for black keys)");
    println!();
    println!("Press ESC or Ctrl+C to quit");
    println!();

    // Initialize audio
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .expect("No output device available");

    println!("Using audio device: {}", device.name()?);

    let config = device.default_output_config()?;
    let config: cpal::StreamConfig = config.into();

    // Shared state for audio thread
    let synth = Arc::new(std::sync::Mutex::new(FmSynth::new(8)));
    let synth_clone = Arc::clone(&synth);

    // Note on/off commands from main thread
    let note_on = Arc::new(AtomicU32::new(0));
    let note_off = Arc::new(AtomicU32::new(0));
    let note_on_clone = Arc::clone(&note_on);
    let note_off_clone = Arc::clone(&note_off);

    let running = Arc::new(AtomicBool::new(true));

    // Build audio stream
    let stream = device.build_output_stream(
        &config,
        move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
            let mut synth = synth_clone.lock().unwrap();

            // Process any pending note on/off
            let on = note_on_clone.swap(0, Ordering::Relaxed);
            if on > 0 {
                synth.note_on((on - 1) as u8);
            }

            let off = note_off_clone.swap(0, Ordering::Relaxed);
            if off > 0 {
                synth.note_off((off - 1) as u8);
            }

            // Generate audio
            for frame in data.chunks_mut(config.channels as usize) {
                let sample = synth.process();
                for s in frame.iter_mut() {
                    *s = sample;
                }
            }
        },
        |err| eprintln!("Audio error: {}", err),
        None,
    )?;

    stream.play()?;

    // Enable raw mode for keyboard input
    enable_raw_mode()?;

    // Main loop - handle keyboard input
    while running.load(Ordering::Relaxed) {
        if event::poll(Duration::from_millis(10))? {
            if let Event::Key(key_event) = event::read()? {
                match key_event.code {
                    KeyCode::Esc => {
                        running.store(false, Ordering::Relaxed);
                    }
                    KeyCode::Char('c') if key_event.modifiers.contains(crossterm::event::KeyModifiers::CONTROL) => {
                        running.store(false, Ordering::Relaxed);
                    }
                    code => {
                        if let Some(note) = midi_note_from_key(code) {
                            match key_event.kind {
                                KeyEventKind::Press => {
                                    note_on.store(note as u32 + 1, Ordering::Relaxed);
                                }
                                KeyEventKind::Release => {
                                    note_off.store(note as u32 + 1, Ordering::Relaxed);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    // Cleanup
    disable_raw_mode()?;
    drop(stream);

    println!("\nGoodbye!");

    Ok(())
}
