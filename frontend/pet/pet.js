// The pet is an SVG. Its face, colour and animation change with the mood.
// Each mood has its own look. The animations are in pet/moods.css.

const MOOD_LOOKS = {
  listening:  { color: "#b9c7d6", eyes: "open",   mouth: "M44 70 Q50 72 56 70",  extra: "ear" },
  calm:       { color: "#9fd8b5", eyes: "soft",   mouth: "M42 69 Q50 75 58 69",  extra: "" },
  confident:  { color: "#8cc8f0", eyes: "open",   mouth: "M40 68 Q50 78 60 68",  extra: "spark" },
  excited:    { color: "#ffd166", eyes: "happy",  mouth: "M39 66 Q50 84 61 66 Z", extra: "spark" },
  nervous:    { color: "#c9b6f2", eyes: "wide",   mouth: "M41 72 L45 69 L50 72 L55 69 L59 72", extra: "sweat" },
  tense:      { color: "#f4a582", eyes: "narrow", mouth: "M42 72 L58 72",       extra: "steam" },
  low_energy: { color: "#a7b4c2", eyes: "sleepy", mouth: "M43 73 Q50 68 57 73", extra: "zz" },
  unknown:    { color: "#d9dee4", eyes: "open",   mouth: "M45 71 L55 71",       extra: "" },
};

function eyesSvg(kind) {
  switch (kind) {
    case "happy":  return `<path d="M33 52 Q37 46 41 52" class="stroke"/><path d="M59 52 Q63 46 67 52" class="stroke"/>`;
    case "soft":   return `<path d="M33 52 Q37 55 41 52" class="stroke"/><path d="M59 52 Q63 55 67 52" class="stroke"/>`;
    case "wide":   return `<circle cx="37" cy="51" r="5.5" class="eye-white"/><circle cx="63" cy="51" r="5.5" class="eye-white"/>
                           <circle cx="37" cy="52" r="2.4" class="pupil"/><circle cx="63" cy="52" r="2.4" class="pupil"/>`;
    case "narrow": return `<path d="M32 49 L42 52" class="stroke"/><path d="M68 49 L58 52" class="stroke"/>
                           <circle cx="37" cy="54" r="2" class="pupil"/><circle cx="63" cy="54" r="2" class="pupil"/>`;
    case "sleepy": return `<path d="M33 54 L41 54" class="stroke"/><path d="M59 54 L67 54" class="stroke"/>`;
    default:       return `<g class="blink"><circle cx="37" cy="52" r="3.4" class="pupil"/><circle cx="63" cy="52" r="3.4" class="pupil"/></g>`;
  }
}

function extraSvg(kind) {
  switch (kind) {
    case "spark": return `<g class="sparks"><path d="M80 22 l2 6 6 2 -6 2 -2 6 -2 -6 -6 -2 6 -2z"/><path d="M16 30 l1.5 4 4 1.5 -4 1.5 -1.5 4 -1.5 -4 -4 -1.5 4 -1.5z"/></g>`;
    case "sweat": return `<path class="sweat" d="M76 36 q4 7 0 10 q-4 -3 0 -10z"/>`;
    case "steam": return `<g class="steam"><path d="M22 22 q-4 -5 0 -10 q4 -5 0 -10"/><path d="M78 22 q-4 -5 0 -10 q4 -5 0 -10"/></g>`;
    case "zz":    return `<text x="72" y="26" class="zz">z</text><text x="80" y="16" class="zz small">z</text>`;
    case "ear":   return `<path class="ear" d="M83 50 q7 -2 7 6 q0 7 -7 6"/>`;
    default:      return "";
  }
}

export function renderPet(container, mood) {
  const look = MOOD_LOOKS[mood] || MOOD_LOOKS.unknown;
  container.className = `pet mood-${mood}`;
  container.innerHTML = `
  <svg viewBox="0 0 100 100" role="img" aria-label="Pet mood: ${mood.replace("_", " ")}">
    <ellipse cx="50" cy="93" rx="26" ry="4" class="shadow"/>
    <g class="body-group">
      <path class="antenna" d="M50 22 Q46 12 52 6"/><circle cx="52" cy="6" r="3" class="antenna-tip" fill="${look.color}"/>
      <path class="body" fill="${look.color}"
        d="M50 20 C74 20 84 40 84 60 C84 80 70 90 50 90 C30 90 16 80 16 60 C16 40 26 20 50 20 Z"/>
      <ellipse cx="38" cy="36" rx="9" ry="5" class="shine"/>
      <circle cx="29" cy="63" r="4.5" class="cheek"/><circle cx="71" cy="63" r="4.5" class="cheek"/>
      ${eyesSvg(look.eyes)}
      <path d="${look.mouth}" class="mouth ${look.mouth.endsWith("Z") ? "filled" : ""}"/>
      <ellipse cx="38" cy="89" rx="7" ry="3.5" class="foot" fill="${look.color}"/>
      <ellipse cx="62" cy="89" rx="7" ry="3.5" class="foot" fill="${look.color}"/>
    </g>
    ${extraSvg(look.extra)}
  </svg>`;
}
