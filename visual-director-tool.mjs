export const SCENE_TOOL = {
  type: "function",
  name: "set_visualizer_scene",
  description:
    "Suggest a creative visual direction for the lyric engine. " +
    "User comfort settings always take precedence.",
  parameters: {
    type: "object",
    properties: {
      mood: {
        type: "string",
        enum: ["calm", "dreamy", "bold", "playful", "dramatic"]
      },
      motion_energy: {
        type: "string",
        enum: ["low", "medium", "high"]
      },
      lyric_emphasis: {
        type: "string",
        enum: ["standard", "accent", "spotlight"]
      }
    },
    required: ["mood", "motion_energy", "lyric_emphasis"],
    additionalProperties: false
  },
  annotations: {
    idempotentHint: true
  }
};
export const DEFAULT_SCENE = Object.freeze({
  mood: "calm",
  motion_energy: "low",
  lyric_emphasis: "standard"
});
export function validScene(args) {
  if (!args || typeof args !== "object" || Array.isArray(args)) return false;
  const properties = SCENE_TOOL.parameters.properties;
  return Object.keys(args).length === 3 &&
    Object.keys(properties).every(
      key => Object.hasOwn(args, key) && properties[key].enum.includes(args[key])
    );
}
