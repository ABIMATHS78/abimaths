// Content for the home page test: the companions (AI personas of the platform), their courses and the
// companion's lines. People, courses, hello lines and three course lines come from the approved concept
// (page.html); the other course lines are new, in the same voice, and only use the course's title, track
// and level.

export const PEOPLE = {
  amahle: { slug: "amahle-ndlovu", name: "Amahle Ndlovu", first: "Amahle", role: "Data scientist · Johannesburg, South Africa",
    tags: ["AI Ethics & Safety", "Data Science"], city: "Johannesburg", tz: "Africa/Johannesburg",
    hello: "Hi, I'm Amahle! What would you like to learn?",
    courses: ["ai-for-everyone", "ai-ethics-governance", "explainable-ai-interpretation", "data-analysis-python-pandas", "statistics-for-data-science"] },
  arjun: { slug: "arjun-sharma", name: "Arjun Sharma", first: "Arjun", role: "Product manager · Gurugram, India",
    tags: ["AI Agents", "AI for Business"], city: "Gurugram", tz: "Asia/Kolkata",
    hello: "Chak de! Let's ship it.",
    courses: ["rag-and-agentic-systems", "ai-at-work-productivity", "ai-strategy-for-leaders", "prompt-engineering", "ai-for-small-business"] },
  hiroshi: { slug: "hiroshi-yamada", name: "Hiroshi Yamada", first: "Hiroshi", role: "Robotics engineer · Nagoya, Japan",
    tags: ["Robotics", "MLOps & Deployment"], city: "Nagoya", tz: "Asia/Tokyo",
    hello: "Hello! When in a hurry, take the careful road.",
    courses: ["mlops-mlflow", "model-serving-deployment", "ml-monitoring-drift", "computer-vision-cnns", "ai-for-everyone"] },
};

// [title, track, level, modules, lessons]
export const COURSES = {
  "ai-for-everyone": ["AI for Everyone: Understanding AI Without Code", "Machine Learning", "Beginner", 4, 12],
  "ai-ethics-governance": ["AI Ethics in Practice: Fairness, Transparency and Accountability", "Responsible AI", "Intermediate", 4, 12],
  "explainable-ai-interpretation": ["Explainable AI: Interpreting Models with SHAP and Beyond", "Responsible AI", "Intermediate", 5, 11],
  "data-analysis-python-pandas": ["Data Analysis with Python and pandas", "Data Science", "Beginner", 4, 12],
  "statistics-for-data-science": ["Statistics for Data Science and AI", "Data Science", "Beginner", 4, 13],
  "rag-and-agentic-systems": ["Building RAG and Agentic Systems", "Generative AI", "Advanced", 5, 20],
  "ai-at-work-productivity": ["Generative AI at Work: Save Hours Every Week", "AI for Business", "Beginner", 4, 12],
  "ai-strategy-for-leaders": ["AI Strategy for Business Leaders", "AI for Business", "Beginner", 4, 12],
  "prompt-engineering": ["Prompt Engineering: From Basics to Advanced Techniques", "Generative AI", "Beginner", 4, 12],
  "ai-for-small-business": ["AI for Small Business and Entrepreneurs", "AI for Business", "Beginner", 4, 12],
  "mlops-mlflow": ["MLOps Foundations: Experiments, Models and Reproducibility with MLflow", "AI Engineering", "Intermediate", 5, 17],
  "model-serving-deployment": ["Deploying and Serving Machine Learning Models", "AI Engineering", "Advanced", 5, 15],
  "ml-monitoring-drift": ["Monitoring Models in Production: Drift, Data Quality and Alerts", "AI Engineering", "Advanced", 5, 15],
  "computer-vision-cnns": ["Computer Vision with Convolutional Neural Networks", "Machine Learning", "Intermediate", 5, 17],
};

// what the companion says when the carousel settles on a course
export const LINES = {
  "ai-for-everyone": "AI without code? A great place to start.",
  "ai-ethics-governance": "AI ethics? My favourite subject.",                  // concept
  "explainable-ai-interpretation": "Explainable AI: let's open the black box.",  // concept
  "data-analysis-python-pandas": "Python and pandas, from the very first step.",
  "statistics-for-data-science": "Statistics for data science. Let's start simple.",
  "rag-and-agentic-systems": "RAG and agents? Ooh, an advanced one.",
  "ai-at-work-productivity": "Save hours every week? Count me in.",
  "ai-strategy-for-leaders": "AI strategy for leaders. Let's plan it together.",
  "prompt-engineering": "Prompting, from basics to advanced. Good pick.",
  "ai-for-small-business": "AI for small business? Let's put it to work.",
  "mlops-mlflow": "MLflow and reproducible experiments. Tidy!",
  "model-serving-deployment": "Deployment, step by step. Good choice.",        // concept
  "ml-monitoring-drift": "Monitoring models in production. An advanced one!",
  "computer-vision-cnns": "Computer vision with CNNs. Let's look closer.",
};
export const START_LINE = "Let's begin!";

export const TRACK_COLOUR = { "Machine Learning": "#5b4cdb", "Responsible AI": "#0f8a6a", "Data Science": "#1f5fd1",
  "Generative AI": "#a14db3", "AI for Business": "#c2620a", "AI Engineering": "#c0263f" };

// the picker row: only the companions built in 3D (AI personas of the platform; no real people), in the concept's order
export const PICK = [
  { key: "amahle", label: "Amahle Ndlovu" },
  { key: "arjun", label: "Arjun Sharma" },
  { key: "hiroshi", label: "Hiroshi Yamada" },
];

// the live site: Start opens the course page there (it is public; signed-out visitors enrol from it via
// /signup?next=..., as the site does on its own course pages)
export const SITE = "https://www.aieverytime.org";
export const courseURL = (slug) => `${SITE}/courses/${encodeURIComponent(slug)}`;
