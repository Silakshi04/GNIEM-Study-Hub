import React, { useEffect, useMemo, useRef, useState } from "react";
import * as faceapi from "face-api.js";
import {
  Upload, Search, Download, Eye, Menu, X, LogIn, LogOut, UserPlus, Camera, CheckCircle2, AlertCircle, Loader2, FileText, CalendarDays, File as FileIcon, ShieldCheck,
  Sparkles,
} from "lucide-react";


type Course = {
  title: string;
  desc: string;
  img: string;
  link: string;
};

type User = {
  id: string;
  name: string;
  email: string;
  password: string; // demo only; not secure
  faceDescriptor?: number[] | null;
  avatarColor?: string;
};

type Note = {
  id: string;
  title: string;
  branch: string;
  semester: string;
  subject: string;
  uploaderId: string;
  uploaderName: string;
  fileName: string;
  fileType: "pdf" | "doc" | "image" | "other";
  fileUrl: string; // Data URL for demo
  sizeKB: number;
  uploadedAt: number;
  downloads: number;
};

const courses: Course[] = [
  {
    title: "Bachelor of Technology in Computer Science (B.Tech CSE)",
    desc: "Learn engineering concepts, programming, and modern technologies like AI, and software development.",
    img: "/BTech.jpg",
    link: "https://gniem.ac.in/computer-science-engg.php",
  },
  {
    title: "Bachelor of Computer Applications (BCA)",
    desc: "Study computer fundamentals, programming languages, databases, and software development.",
    img: "/bca.jpg",
    link: "https://gniem.ac.in/bca.php",
  },
  {
    title: "Bachelor of Science in Fashion Design (B.Sc Fashion Design)",
    desc: "Explore fashion illustration, textile design, garment construction, and latest fashion trends.",
    img: "/Fashion-Design.jpg",
    link: "https://gniem.ac.in/fashion-design.php",
  },
  {
    title: "Bachelor of Hotel Management and Catering Technology (BHMCT)",
    desc: "Learn hospitality management, food production, catering services, and customer service skills.",
    img: "/Hotel.jpg",
    link: "https://gniem.ac.in/hm.php",
  },
  {
    title: "Bachelor of Technology in Electrical Engineering (B.Tech EE)",
    desc: "Learn electrical engineering concepts, circuits, and modern technologies.",
    img: "/Electrical.jpg",
    link: "https://gniem.ac.in/electrical.php",
  },
  {
    title: "Bachelor of Vocation in Hotel Management (B.Voc HM)",
    desc: "Explore hospitality management, food production, catering services, and modern hotel industry skills.",
    img: "/BVOC.png",
    link: "https://gniem.ac.in/b-voc.php",
  },
];

/**
 * Utilities
 */
const uid = () => Math.random().toString(36).slice(2) + Date.now().toString(36);
const branches = ["CSE", "BSC(FD)", "BHMCT", "BVOC", "Civil", "Electrical", "BCA"];
const semesters = ["1", "2", "3", "4", "5", "6", "7", "8"];

const subjectsByBranch: Record<string, string[]> = {
  CSE: ["Data Structures", "Artifical Intelligence", "DBMS", "Operating Systems", "Computer Networks", "ML", "Cloud Computing", "Compiler Design", "MAD", "IES"],
  BCA: ["C Programming", "Java", "DBMS", "Web Development", "Software Engineering"],

  "BSC(FD)": [
    "Fashion Illustration",
    "Textile Design",
    "Garment Construction",
    "Fashion Merchandising",
    "Pattern Making"
  ],

  BHMCT: [
    "Food Production",
    "Food & Beverage Service",
    "Housekeeping",
    "Front Office",
    "Hospitality Management"
  ],

  Electrical: [
    "Power Systems",
    "Electrical Machines",
    "Control Systems",
    "Circuit Theory",
    "Power Electronics"
  ],

  BVOC: [
    "Hotel Operations",
    "Food Production",
    "Customer Service",
    "Hospitality Marketing",
    "Event Management"
  ],

  Civil: [
    "Structural Analysis",
    "Geotechnical Engineering",
    "Surveying",
    "Transportation Engineering",
    "Environmental Engineering"
  ]
};

const gradientFor = (i: number) =>
  [
    "from-violet-600 to-fuchsia-600",
    "from-teal-500 to-emerald-600",
    "from-sky-500 to-indigo-600",
    "from-amber-500 to-rose-600",
    "from-rose-500 to-pink-600",
    "from-blue-600 to-cyan-600",
  ][i % 6];

function classNames(...xs: (string | false | null | undefined)[]) {
  return xs.filter(Boolean).join(" ");
}

/**
 * Local Storage helpers
 */
const LS_USERS = "cns_users_v1";
const LS_NOTES = "cns_notes_v1";
const LS_AUTH = "cns_auth_v1";

function readLS<T>(key: string, fallback: T): T {
  try {
    const v = localStorage.getItem(key);
    return v ? (JSON.parse(v) as T) : fallback;
  } catch {
    return fallback;
  }
}
function writeLS<T>(key: string, value: T) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch { }
}

/**
 * Toasts
 */
type Toast = { id: string; type: "success" | "error" | "info"; title: string; desc?: string };
function useToasts() {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const push = (t: Omit<Toast, "id">) => {
    const id = uid();
    setToasts((prev) => [...prev, { id, ...t }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((x) => x.id !== id));
    }, 3500);
  };
  const remove = (id: string) => setToasts((p) => p.filter((x) => x.id !== id));
  return { toasts, push, remove };
}

/**
 * Face recognition (face-api.js) helpers
 */
const MODEL_URL = "https://raw.githubusercontent.com/justadudewhohacks/face-api.js/master/weights";
async function loadFaceModels() {
  await Promise.all([
    faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
    faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
    faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL),
  ]);
}
async function getFaceDescriptorFromVideo(video: HTMLVideoElement): Promise<Float32Array | null> {
  const detection = await faceapi
    .detectSingleFace(video, new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.5 }))
    .withFaceLandmarks()
    .withFaceDescriptor();
  if (!detection) return null;
  return detection.descriptor;
}
function descriptorDistance(a: number[], b: number[]) {
  let s = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) s += (a[i] - b[i]) * (a[i] - b[i]);
  return Math.sqrt(s);
}

/**
 * Components
 */
function Brand() {
  return (
    <div className="flex">
      <img src="/LOGO.jpg" alt="logo" className="w-20 pr-2 " />
      <h1 className="font-bold text-3xl my-auto max-lg:hidden ">
        GNIEM Study-Hub
      </h1>
    </div>

  );
}

function Navbar({
  onNavigate,
  current,
  user,
  onLogin,
  onLogout,

}: {
  onNavigate: (id: string) => void;
  current: string;
  user: User | null;
  onLogin: () => void;
  onLogout: () => void;

}) {
  const [open, setOpen] = useState(false);
  const links = [
    { id: "home", label: "Home" },
    { id: "upload", label: "Upload Notes" },
    { id: "courses", label: "Courses Offered" },
    { id: "browse", label: "Browse Notes" },
  ];
  return (
    <header className="sticky top-0 z-50 backdrop-blur-xl bg-white font-bold text-lg  py-4 text-[#1f3558] border-b border-slate-200/60 ">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="flex h-16  items-center justify-between">
          <button onClick={() => onNavigate("home")} className="flex items-center gap-3">
            <Brand />
          </button>
          <nav className="hidden md:flex items-center gap-1">
            {links.map((l) => (
              <button
                key={l.id}
                onClick={() => onNavigate(l.id)}
                className={classNames(
                  "px-3 py-2 rounded-lg cursor-pointer transition duration-300 text-[16px]",
                  current === l.id
                    ? "bg-slate-900 text-[#fff] dark:bg-white "
                    : "text-[#1f3558]"
                )}
              >
                {l.label}
              </button>
            ))}
          </nav>
          <div className="flex items-center gap-2">

            {user ? (
              <div className="flex items-center gap-2">
                <div className="hidden sm:flex items-center gap-2 rounded-xl border border-slate-200 dark:border-slate-700 px-3 py-1.5">
                  <span
                    className="inline-flex h-7 w-7 items-center justify-center rounded-lg text-white text-xs font-semibold"
                    style={{ background: user.avatarColor || "#6366F1" }}
                  >
                    {user.name.slice(0, 1).toUpperCase()}
                  </span>
                  <span className="text-md font-medium text-black ">{user.name}</span>
                </div>
                <button
                  onClick={onLogout}
                  className="inline-flex items-center gap-2 rounded-xl bg-[#1f3558] px-6 py-3 text-lg font-medium text-white shadow-lg shadow-indigo-200 dark:shadow-transparent cursor-pointer hover:bg-[#990033] transition duration-300"
                >
                  <LogOut size={16} />
                  <span className="hidden sm:inline">Logout</span>
                </button>
              </div>
            ) : (
              <button
                onClick={onLogin}
                className="inline-flex items-center gap-2 rounded-xl bg-[#1f3558] px-6 py-3 text-lg font-medium text-white shadow-lg shadow-indigo-200 dark:shadow-transparent cursor-pointer hover:bg-[#990033] transition duration-300"
              >
                <LogIn size={16} />
                <span className="hidden sm:inline">Login</span>
              </button>
            )}
            <button
              onClick={() => setOpen((s) => !s)}
              className="md:hidden inline-flex h-9 w-9 items-center justify-center rounded-xl border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200"
            >
              {open ? <X size={18} /> : <Menu size={18} />}
            </button>
          </div>
        </div>
      </div>
      {/* Mobile */}
      {open && (
        <div className="md:hidden border-t border-slate-200 dark:border-slate-800">
          <nav className="px-4 py-3 flex flex-col gap-1">
            {[
              { id: "home", label: "Home" },
              { id: "upload", label: "Upload Notes" },
              { id: "courses", label: "Courses Offered" },
              { id: "browse", label: "Browse Notes" },

            ].map((l) => (
              <button
                key={l.id}
                onClick={() => {
                  onNavigate(l.id);
                  setOpen(false);
                }}
                className={classNames(
                  "w-full text-left px-3 py-2.5 rounded-xl text-sm font-medium transition",
                  current === l.id
                    ? "bg-black-900 text-white dark:bg-white dark:text-slate-900"
                    : "text-slate-700 hover:bg-slate-100 dark:text-slate-200 dark:hover:bg-slate-800"
                )}
              >
                {l.label}
              </button>
            ))}
          </nav>
        </div>
      )}
    </header>
  );
}

function Hero({ onCTA }: { onCTA: (id: string) => void }) {
  return (
    <section id="home" className="relative">
      <div className="absolute inset-0">
        <img
          className="h-[92vh] w-full object-cover"
          src="/Gniem.webp"
          alt=""
        />
        <div className="absolute inset-0 " />
      </div>
      <div className="relative mx-auto max-w-7xl px-6 lg:px-8">
        <div className="flex h-[96vh] flex-col justify-center gap-6">

          <h1 className="max-w-3xl text-5xl md:text-5xl lg:text-6xl font-semibold tracking-tight text-white">
            Upload & Access College Notes Easily
          </h1>
          <p className="max-w-2xl text-xl font-semibold text-slate-200">Notes for every branch and semester — by students, for students.</p>
          <div className="flex flex-wrap gap-3">
            <button
              onClick={() => onCTA("upload")}
              className="group inline-flex items-center gap-2 rounded-xl bg-white px-5 py-3 text-lg font-semibold text-slate-900 shadow-lg cursor-pointer shadow-black/10"
            >
              <Upload size={18} />
              Upload Notes
            </button>
            <button
              onClick={() => onCTA("browse")}
              className="inline-flex items-center gap-2 rounded-xl bg-white/10 px-5 py-3 text-lg font-semibold cursor-pointer text-white ring-1 ring-white/20 backdrop-blur hover:bg-white/15"
            >
              <Search size={18} />
              Browse Notes
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}

function Card({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={classNames("rounded-2xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 backdrop-blur shadow-sm", className)}>
      {children}
    </div>
  );
}

function SectionTitle({ title, desc }: { icon?: React.ReactNode; title: string; desc?: string }) {
  return (
    <div className="mb-6 flex items-start gap-3">
      {/* {icon && (
        <span className="mt-1 inline-flex h-9 w-9 items-center justify-center rounded-xl bg-slate-900 text-white dark:bg-white dark:text-slate-900">
          {icon}
        </span>
      )} */}
      <div>
        <h2 className="md:text-[42px] text-[36px] font-bold text-white">{title}</h2>
        {desc && <p className="text-2xl text-slate-400 mt-4">{desc}</p>}
      </div>
    </div>
  );
}

function Toasts({ toasts, remove }: { toasts: Toast[]; remove: (id: string) => void }) {
  return (
    <div className="pointer-events-none fixed inset-x-0 bottom-4 z-[100] flex flex-col items-center gap-2 px-4">
      {toasts.map((t) => (
        <div
          key={t.id}
          className={classNames(
            "pointer-events-auto w-full max-w-sm rounded-xl border px-4 py-3 shadow-lg backdrop-blur bg-white/90 dark:bg-slate-900/80",
            t.type === "success" && "border-emerald-200 dark:border-emerald-900",
            t.type === "error" && "border-rose-200 dark:border-rose-900",
            t.type === "info" && "border-slate-200 dark:border-slate-800"
          )}
        >
          <div className="flex items-start gap-3">
            <span
              className={classNames(
                "mt-0.5 inline-flex h-8 w-8 items-center justify-center rounded-lg",
                t.type === "success" && "bg-emerald-600 text-white",
                t.type === "error" && "bg-rose-600 text-white",
                t.type === "info" && "bg-slate-900 text-white dark:bg-white dark:text-slate-900"
              )}
            >
              {t.type === "success" ? <CheckCircle2 size={18} /> : t.type === "error" ? <AlertCircle size={18} /> : <Sparkles size={18} />}
            </span>
            <div className="flex-1">
              <div className="text-sm font-semibold text-slate-900 dark:text-white">{t.title}</div>
              {t.desc && <div className="text-xs text-slate-600 dark:text-slate-300 mt-0.5">{t.desc}</div>}
            </div>
            <button onClick={() => remove(t.id)} className="text-slate-500 hover:text-slate-700 dark:text-slate-400 dark:hover:text-slate-200 text-sm">
              ✕
            </button>
          </div>
        </div>
      ))}
    </div>
  );
}

/**
 * Auth Modal
 */
function AuthModal({
  open,
  onClose,
  onAuth,
  mode,
  setMode,
  pushToast,
}: {
  open: boolean;
  onClose: () => void;
  onAuth: (user: User) => void;
  mode: "login" | "signup";
  setMode: (m: "login" | "signup") => void;
  pushToast: (t: Omit<Toast, "id">) => void;
}) {
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [cameraReady, setCameraReady] = useState(false);
  const [faceDescriptor, setFaceDescriptor] = useState<number[] | null>(null);
  const [modelLoaded, setModelLoaded] = useState(false);

  useEffect(() => {
    if (!open || mode !== "signup") return;
    let mounted = true;
    (async () => {
      try {
        await loadFaceModels();
        if (mounted) setModelLoaded(true);
      } catch {
        pushToast({ type: "error", title: "Could not load face models", desc: "Face capture may be unavailable." });
      }
    })();
    return () => {
      mounted = false;
    };
  }, [open, mode, pushToast]);

  useEffect(() => {
    if (!open || mode !== "signup" || !modelLoaded) return;
    let cancelled = false;
    (async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 }, audio: false });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
          setCameraReady(true);
        }
      } catch {
        pushToast({ type: "error", title: "Camera access denied", desc: "Enable camera to capture your face for signup." });
      }
    })();
    return () => {
      cancelled = true;
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      setCameraReady(false);
    };
  }, [open, mode, modelLoaded, pushToast]);

  const captureFace = async () => {
    if (!videoRef.current) return;
    try {
      const descriptor = await getFaceDescriptorFromVideo(videoRef.current);
      if (!descriptor) {
        pushToast({ type: "error", title: "No face detected", desc: "Please center your face and try again." });
        return;
      }
      setFaceDescriptor(Array.from(descriptor));
      pushToast({ type: "success", title: "Face captured", desc: "We'll use this to verify uploads." });
    } catch {
      pushToast({ type: "error", title: "Face capture failed" });
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    try {
      const users = readLS<User[]>(LS_USERS, []);
      if (mode === "signup") {
        if (!name || !email || !password) {
          pushToast({ type: "error", title: "Missing fields", desc: "Please fill name, email, password." });
          setBusy(false);
          return;
        }
        if (users.some((u) => u.email.toLowerCase() === email.toLowerCase())) {
          pushToast({ type: "error", title: "Email already exists" });
          setBusy(false);
          return;
        }
        if (!faceDescriptor) {
          pushToast({ type: "error", title: "Face not captured", desc: "Capture your face to continue." });
          setBusy(false);
          return;
        }
        const newUser: User = {
          id: uid(),
          name,
          email,
          password,
          faceDescriptor,
          avatarColor: `hsl(${Math.floor(Math.random() * 360)} 70% 50%)`,
        };
        const next = [...users, newUser];
        writeLS(LS_USERS, next);
        onAuth(newUser);
        pushToast({ type: "success", title: "Account created", desc: "You are now signed in." });
        onClose();
      } else {
        const found = users.find((u) => u.email.toLowerCase() === email.toLowerCase() && u.password === password);
        if (!found) {
          pushToast({ type: "error", title: "Invalid credentials" });
          setBusy(false);
          return;
        }
        onAuth(found);
        pushToast({ type: "success", title: "Welcome back", desc: `Hi, ${found.name}!` });
        onClose();
      }
    } finally {
      setBusy(false);
    }
  };

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-[90] grid place-items-center bg-black/50 p-4 backdrop-blur-sm">
      <Card className="w-full max-w-2xl p-0 overflow-hidden">
        <div className="grid md:grid-cols-5">
          <div className={"relative hidden md:block md:col-span-2 p-6 text-white bg-[#903]"}>
            <div className="absolute inset-0 bg-black/10" />
            <div className="relative">
              <div className="mb-4 inline-flex h-12 w-12 items-center justify-center rounded-xl bg-white/15 ring-1 ring-white/20">
                <img src="LOGO.jpg" alt="LOGO" className="" />
              </div>
              <h3 className="text-xl font-semibold">Join GNIEM Study-Hub</h3>
              <p className="mt-2 text-md text-white/85">
                Upload verified notes and get access to curated materials from every branch and semester.
              </p>
              <ul className="mt-6 space-y-2 text-md">
                <li className="flex items-center gap-2"><CheckCircle2 size={16} /> Face-verified uploads</li>
                <li className="flex items-center gap-2"><CheckCircle2 size={16} /> Fast search & filters</li>
                <li className="flex items-center gap-2"><CheckCircle2 size={16} /> Clean, responsive UI</li>
              </ul>
            </div>
          </div>
          <div className="md:col-span-3 p-6">
            <div className="mb-4 flex items-center justify-between">
              <h3 className="text-2xl font-semibold text-slate-900 dark:text-white">{mode === "signup" ? "Create account" : "Welcome back"}</h3>
              <button onClick={onClose} className="rounded-lg p-2 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"><X size={18} /></button>
            </div>

            <form onSubmit={handleSubmit} className="space-y-4">
              {mode === "signup" && (
                <div>
                  <label className="text-lg font-medium text-slate-700 dark:text-slate-200">Name</label>
                  <input
                    className="mt-1 w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-indigo-500"
                    placeholder="Your name"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                  />
                </div>
              )}
              <div>
                <label className="text-lg font-medium text-slate-700 dark:text-slate-200">Email</label>
                <input
                  type="email"
                  className="mt-1 w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-indigo-500"
                  placeholder="you@gmail.com"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
              </div>
              <div>
                <label className="text-lg font-medium text-slate-700 dark:text-slate-200">Password</label>
                <input
                  type="password"
                  className="mt-1 w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-indigo-500"
                  placeholder="••••••••"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />
              </div>

              {mode === "signup" && (
                <div className="rounded-2xl border border-slate-200 dark:border-slate-800 p-4">
                  <div className="flex items-center justify-between mb-2">
                    <div className="flex items-center gap-2 text-md font-medium text-slate-800 dark:text-slate-100">
                      <Camera size={16} /> Face capture for verification
                    </div>
                    <div className="text-sm text-slate-500">
                      {modelLoaded ? (cameraReady ? "Camera ready" : "Starting camera…") : "Loading models…"}
                    </div>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div className="rounded-xl overflow-hidden bg-slate-900 aspect-[4/3] flex items-center justify-center">
                      <video ref={videoRef} className="h-full w-full object-cover" playsInline muted />
                    </div>
                    <div className="flex flex-col gap-2">
                      <p className="text-sm text-slate-600 dark:text-slate-300">
                        We store a mathematical representation of your face (not photos) to verify note uploads.
                      </p>
                      <button
                        type="button"
                        onClick={captureFace}
                        className="inline-flex items-center justify-center gap-2 rounded-xl bg-slate-900 px-3 py-2 text-md font-medium text-white dark:bg-white dark:text-slate-900"
                      >
                        <CheckCircle2 size={16} />
                        Capture face
                      </button>
                      <div className="text-md">
                        {faceDescriptor ? (
                          <span className="inline-flex items-center gap-1 text-emerald-600"><CheckCircle2 size={14} /> Face saved</span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-slate-500"><AlertCircle size={14} /> Not captured yet</span>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              <button
                disabled={busy}
                className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-[#1f3558] px-4 py-2.5 text-lg cursor-pointer font-semibold text-white shadow-lg shadow-indigo-200 dark:shadow-transparent disabled:opacity-60"
              >
                {busy ? <Loader2 className="animate-spin" size={16} /> : mode === "signup" ? <UserPlus size={16} /> : <LogIn size={16} />}
                {mode === "signup" ? "Create account" : "Sign in"}
              </button>
            </form>

            <div className="mt-4 text-center text-lg text-slate-600 dark:text-slate-300">
              {mode === "signup" ? (
                <>
                  Already have an account?{" "}
                  <button className="font-semibold text-indigo-600 hover:underline" onClick={() => setMode("login")}>
                    Sign in
                  </button>
                </>
              ) : (
                <>
                  New here?{" "}
                  <button className="font-semibold text-indigo-600 hover:underline" onClick={() => setMode("signup")}>
                    Create account
                  </button>
                </>
              )}
            </div>
          </div>
        </div>
      </Card>
    </div>
  );
}

/**
 * Upload Notes
 */
function UploadNotes({
  user,
  onLogin,
  onUploaded,
  pushToast,
}: {
  user: User | null;
  onLogin: () => void;
  onUploaded: (note: Note) => void;
  pushToast: (t: Omit<Toast, "id">) => void;
}) {
  const [title, setTitle] = useState("");
  const [branch, setBranch] = useState(branches[0]);
  const [semester, setSemester] = useState(semesters[0]);
  const [subject, setSubject] = useState(subjectsByBranch[branches[0]][0]);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Face verification during upload
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [cameraOn, setCameraOn] = useState(false);
  const [modelsReady, setModelsReady] = useState(false);
  const [verified, setVerified] = useState(false);

  useEffect(() => {
    // reset subject when branch changes
    setSubject(subjectsByBranch[branch][0]);
  }, [branch]);

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        await loadFaceModels();
        if (mounted) setModelsReady(true);
      } catch { }
    })();
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    if (!user) return;
    let cancelled = false;
    (async () => {
      if (!modelsReady) return;
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 }, audio: false });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
          setCameraOn(true);
        }
      } catch {
        pushToast({ type: "error", title: "Camera access denied", desc: "Enable camera to verify identity before upload." });
      }
    })();
    return () => {
      cancelled = true;
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      setCameraOn(false);
    };
  }, [user, modelsReady, pushToast]);

  useEffect(() => {
    return () => {
      // cleanup
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  const onFileChange = (f: File | null) => {
    setFile(f);
    if (f && f.type.startsWith("image/")) {
      const r = new FileReader();
      r.onload = () => setPreview(r.result as string);
      r.readAsDataURL(f);
    } else {
      setPreview(null);
    }
  };

  const verifyFace = async () => {
    if (!user?.faceDescriptor) {
      pushToast({ type: "error", title: "No face profile", desc: "Please re-signup to capture your face." });
      return;
    }
    if (!videoRef.current) return;
    const descriptor = await getFaceDescriptorFromVideo(videoRef.current);
    if (!descriptor) {
      pushToast({ type: "error", title: "No face detected", desc: "Make sure your face is visible." });
      return;
    }
    const distance = descriptorDistance(user.faceDescriptor, Array.from(descriptor));
    const threshold = 0.55; // lower is stricter
    if (distance < threshold) {
      setVerified(true);
      pushToast({ type: "success", title: "Identity verified", desc: `Match score: ${(1 - distance).toFixed(2)}` });
    } else {
      setVerified(false);
      pushToast({ type: "error", title: "Face mismatch", desc: "Verification failed. Try again with better lighting." });
    }
  };

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user) {
      onLogin();
      return;
    }
    if (!title || !branch || !semester || !subject || !file) {
      pushToast({ type: "error", title: "Missing fields", desc: "Please fill all fields and attach a file." });
      return;
    }
    if (!verified) {
      pushToast({ type: "error", title: "Verification required", desc: "Please verify your face before uploading." });
      return;
    }
    setBusy(true);
    try {
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const r = new FileReader();
        r.onload = () => resolve(r.result as string);
        r.onerror = () => reject(new Error("File read error"));
        r.readAsDataURL(file);
      });
      const sizeKB = Math.round(file.size / 1024);
      let fileType: Note["fileType"] = "other";
      if (file.type.includes("pdf")) fileType = "pdf";
      else if (file.type.includes("msword") || file.name.endsWith(".doc") || file.name.endsWith(".docx")) fileType = "doc";
      else if (file.type.startsWith("image/")) fileType = "image";

      const note: Note = {
        id: uid(),
        title,
        branch,
        semester,
        subject,
        uploaderId: user.id,
        uploaderName: user.name,
        fileName: file.name,
        fileType,
        fileUrl: dataUrl,
        sizeKB,
        uploadedAt: Date.now(),
        downloads: 0,
      };
      const notes = readLS<Note[]>(LS_NOTES, []);
      writeLS(LS_NOTES, [note, ...notes]);
      onUploaded(note);
      pushToast({ type: "success", title: "Upload successful", desc: "Your note is now listed." });
      // reset
      setTitle("");
      setBranch(branches[0]);
      setSemester(semesters[0]);
      setSubject(subjectsByBranch[branches[0]][0]);
      setFile(null);
      setPreview(null);
      setVerified(false);
    } catch {
      pushToast({ type: "error", title: "Upload failed", desc: "Something went wrong." });
    } finally {
      setBusy(false);
    }
  };

  return (
    <section id="upload" className="py-12 mt-2 sm:py-16">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <SectionTitle icon={<Upload size={22} />} title="Upload Notes" desc="Attach your notes and verify with your face to ensure authenticity." />
        {!user && (
          <Card className="p-8 mb-6 border-dashed">
            <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
              <div>
                <div className="text-2xl font-semibold text-slate-900 dark:text-white">Sign in to upload</div>
                <p className="text-xl text-slate-600 dark:text-slate-300">You need an account with face capture for verified uploads.</p>
              </div>
              <button
                onClick={onLogin}
                className="inline-flex items-center gap-2 rounded-xl bg-slate-900 px-4 py-2.5 text-lg font-medium text-white dark:bg-white dark:text-slate-900"
              >
                <LogIn size={16} />
                Login / Signup
              </button>
            </div>
          </Card>
        )}

        <div className={classNames("grid gap-6 md:grid-cols-5", !user && "pointer-events-none opacity-60")}>
          <Card className="md:col-span-3 p-6">
            <form onSubmit={submit} className="space-y-5">
              <div className="grid sm:grid-cols-2 gap-4">
                <div>
                  <label className="text-lg font-medium text-slate-800 dark:text-slate-100">Title</label>
                  <input
                    className="mt-1 w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2.5 text-lg"
                    placeholder="e.g., DBMS Unit 1 Handwritten Notes"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                  />
                </div>
                <div>
                  <label className="text-lg font-medium text-slate-800 dark:text-slate-100">Branch</label>
                  <select
                    className="mt-1 w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2.5 text-lg"
                    value={branch}
                    onChange={(e) => setBranch(e.target.value)}
                  >
                    {branches.map((b) => (
                      <option key={b} value={b}>
                        {b}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="text-lg font-medium text-slate-800 dark:text-slate-100">Semester</label>
                  <select
                    className="mt-1 w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2.5 text-lg"
                    value={semester}
                    onChange={(e) => setSemester(e.target.value)}
                  >
                    {semesters.map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="text-lg font-medium text-slate-800 dark:text-slate-100">Subject</label>
                  <select
                    className="mt-1 w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2.5 text-lg"
                    value={subject}
                    onChange={(e) => setSubject(e.target.value)}
                  >
                    {(subjectsByBranch[branch] || ["General"]).map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div>
                <label className="text-lg font-medium text-slate-800 dark:text-slate-100">File</label>
                <div className="mt-1 grid gap-3 sm:grid-cols-3">
                  <label className="sm:col-span-2 flex cursor-pointer items-center justify-between gap-3 rounded-xl border border-dashed border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-4 py-3 transition hover:bg-slate-50 dark:hover:bg-slate-900">
                    <div className="flex items-center gap-3">
                      <span className="inline-flex h-9 w-9 items-center justify-center rounded-lg bg-slate-900 text-white dark:bg-white dark:text-slate-900">
                        <Upload size={16} />
                      </span>
                      <div className="text-lg">
                        <div className="font-medium text-slate-900 dark:text-white">{file ? file.name : "Choose file"}</div>
                        <div className="text-md text-slate-500">PDF, DOC, Images supported</div>
                      </div>
                    </div>
                    <input
                      type="file"
                      accept=".pdf,.doc,.docx,image/*"
                      className="hidden"
                      onChange={(e) => onFileChange(e.target.files?.[0] || null)}
                    />
                    <span className="text-md rounded-lg bg-slate-100 dark:bg-slate-800 px-2 py-1">Browse</span>
                  </label>
                  <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 p-3 text-sm text-slate-600 dark:text-slate-300">
                    <div className="font-semibold text-slate-800 dark:text-slate-200 mb-1">Requirements</div>
                    <ul className="list-disc pl-4 space-y-1">
                      <li>Max 10 MB</li>
                      <li>Clear handwriting or typed</li>
                      <li>No personal data</li>
                    </ul>
                  </div>
                </div>
                {preview && <img src={preview} alt="preview" className="mt-3 h-40 w-auto rounded-xl border border-slate-200 dark:border-slate-800 object-cover" />}
              </div>

              <div className="grid sm:grid-cols-2 gap-4">
                <div className="rounded-2xl border border-slate-200 dark:border-slate-800 p-4">
                  <div className="mb-2 flex items-center justify-between">
                    <div className="text-lg font-semibold text-slate-800 dark:text-slate-100">Face verification</div>
                    <div className="text-md text-slate-500">{cameraOn ? "Camera on" : "Camera off"}</div>
                  </div>
                  <div className="aspect-[4/3] overflow-hidden rounded-xl bg-slate-900 flex items-center justify-center">
                    <video ref={videoRef} className="h-full w-full object-cover" playsInline muted />
                  </div>
                  <div className="mt-3 flex items-center gap-2 md:flex-row flex-col">
                    <button
                      type="button"
                      onClick={verifyFace}
                      className="inline-flex items-center gap-2 rounded-xl bg-slate-900 px-3 py-2 text-lg font-medium text-white dark:bg-white dark:text-slate-900"
                    >
                      <ShieldCheck size={16} />
                      Verify me
                    </button>
                    {verified ? (
                      <span className="text-lg inline-flex items-center gap-1 text-emerald-600"><CheckCircle2 size={14} /> Verified</span>
                    ) : (
                      <span className="text-lg inline-flex items-center gap-1 text-slate-500"><AlertCircle size={14} /> Not verified</span>
                    )}
                  </div>
                </div>

                <div className="rounded-2xl border border-slate-200 dark:border-slate-800 p-4">
                  <div className="text-lg font-semibold text-slate-800 dark:text-slate-100 mb-2">Summary</div>
                  <ul className="text-lg text-slate-600 dark:text-slate-300 space-y-1">
                    <li><span className="font-medium text-slate-800 dark:text-slate-100">Title:</span> {title || "—"}</li>
                    <li><span className="font-medium text-slate-800 dark:text-slate-100">Branch:</span> {branch}</li>
                    <li><span className="font-medium text-slate-800 dark:text-slate-100">Semester:</span> {semester}</li>
                    <li><span className="font-medium text-slate-800 dark:text-slate-100">Subject:</span> {subject}</li>
                    <li><span className="font-medium text-slate-800 dark:text-slate-100">File:</span> {file ? `${file.name} (${Math.round(file.size / 1024)} KB)` : "—"}</li>
                  </ul>
                  <button
                    disabled={busy}
                    className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 px-4 py-2.5 text-lg font-semibold text-white shadow-lg shadow-indigo-200 dark:shadow-transparent disabled:opacity-60"
                  >
                    {busy ? <Loader2 className="animate-spin" size={16} /> : <Upload size={16} />}
                    Upload note
                  </button>
                </div>
              </div>
            </form>
          </Card>

          <Card className="md:col-span-2 p-0 overflow-hidden">
            <div className={classNames("h-44 bg-gradient-to-br", gradientFor(1))} />
            <div className="p-6">
              <SectionTitle icon={<Sparkles size={18} />} title="Tips for great notes" />
              <ul className="space-y-3 text-lg text-slate-700 dark:text-slate-300">
                <li className="flex gap-2"><CheckCircle2 className="mt-1.5 text-emerald-600" size={16} /> Write neat and well-structured notes</li>
                <li className="flex gap-2"><CheckCircle2 className="mt-1.5 text-emerald-600" size={16} /> Add chapter/unit in the title</li>
                <li className="flex gap-2"><CheckCircle2 className="mt-1.5 text-emerald-600" size={16} /> Avoid unnecessary or personal information</li>
                <li className="flex gap-2"><CheckCircle2 className="mt-1.5 text-emerald-600" size={16} /> Verify identity to build trust</li>
              </ul>
            </div>
          </Card>
        </div>
      </div>
    </section>
  );
}
//Courses Offered//
const Courses: React.FC = () => {
  return (
    <div id="courses" className="py-16 px-8 bg-gray-100 scroll-mt-24">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <h1 className="text-[#1f3558] md:text-[42px] text-[36px] font-bold ">
          Courses Offered
        </h1>
        <p className="text-2xl text-[#2a4773] mt-4">Explore courses available across different branches and semesters.</p>

        <div className="grid md:grid-cols-2 mt-14 gap-8">
          {courses.map((course, index) => (
            <div
              key={index}
              className="bg-white rounded-2xl shadow-lg overflow-hidden hover:scale-105 transition duration-300"
            >
              <img
                src={course.img}
                alt={course.title}
                className="w-full object-cover"
              />
              <div className="p-5">
                <h2 className="text-xl text-black font-semibold mb-2">{course.title}</h2>
                <p className="text-black text-md">{course.desc}</p>

                <a href={course.link} target="_blank" rel="noopener noreferrer">
                  <button className="mt-4 px-4 py-2 bg-[#1f3558] text-white rounded-lg hover:bg-[#990033] transition duration-300">
                    Learn More
                  </button>
                </a>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};




/**
 * Browse Notes
 */
function BrowseNotes({ notes, currentUser }: { notes: Note[]; currentUser: User | null; onDownload: (id: string) => void }) {
  const [q, setQ] = useState("");
  const [branch, setBranch] = useState<string>("All");
  const [semester, setSemester] = useState<string>("All");
  const [subject, setSubject] = useState<string>("All");

  const subjects = useMemo(() => {
    const set = new Set<string>();
    notes.forEach((n) => set.add(n.subject));
    return ["All", ...Array.from(set).sort()];
  }, [notes]);

  const filtered = useMemo(() => {
    return notes.filter((n) => {
      const matchesQuery =
        q.trim().length === 0 ||
        n.title.toLowerCase().includes(q.toLowerCase()) ||
        n.subject.toLowerCase().includes(q.toLowerCase()) ||
        n.uploaderName.toLowerCase().includes(q.toLowerCase());
      const matchesBranch = branch === "All" || n.branch === branch;
      const matchesSem = semester === "All" || n.semester === semester;
      const matchesSubject = subject === "All" || n.subject === subject;
      return matchesQuery && matchesBranch && matchesSem && matchesSubject;
    });
  }, [notes, q, branch, semester, subject]);

  const download = (n: Note) => {
    const a = document.createElement("a");
    a.href = n.fileUrl;
    a.download = n.fileName || `${n.title}.file`;
    a.click();
    // update download count
    const all = readLS<Note[]>(LS_NOTES, []);
    const next = all.map((x) => (x.id === n.id ? { ...x, downloads: x.downloads + 1 } : x));
    writeLS(LS_NOTES, next);
  };

  return (
    <section id="browse" className="py-12 sm:py-16">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <SectionTitle icon={<Search size={22} />} title="Browse Notes" desc="Search and filter by branch, semester, and subject." />

        <Card className="p-4 mb-6">
          <div className="grid gap-3 md:grid-cols-12">
            <div className="md:col-span-5">
              <div className="relative">
                <Search className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" size={18} />
                <input
                  className="w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-white text-black pl-10 pr-3 py-2.5 text-lg"
                  placeholder="Search by title, subject, uploader…"
                  value={q}
                  onChange={(e) => setQ(e.target.value)}
                />
              </div>
            </div>
            <div className="md:col-span-7 grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="flex items-center gap-2 rounded-xl border border-slate-300 dark:border-slate-700 bg-white text-black px-3">

                <select className="w-full bg-transparent py-2.5 text-lg outline-none" value={branch} onChange={(e) => setBranch(e.target.value)}>
                  <option>All</option>
                  {branches.map((b) => (
                    <option key={b} value={b}>
                      {b}
                    </option>
                  ))}
                </select>
              </div>
              <div className="rounded-xl border border-slate-300 dark:border-slate-700 bg-white text-black px-3">
                <select className="w-full bg-transparent py-2.5 text-lg outline-none" value={semester} onChange={(e) => setSemester(e.target.value)}>
                  <option>All</option>
                  {semesters.map((s) => (
                    <option key={s} value={s}>
                      Sem {s}
                    </option>
                  ))}
                </select>
              </div>
              <div className="rounded-xl border border-slate-300 dark:border-slate-700 bg-white text-black px-3">
                <select className="w-full bg-transparent py-2.5 text-lg outline-none" value={subject} onChange={(e) => setSubject(e.target.value)}>
                  {subjects.map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </div>
        </Card>

        <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
          {filtered.length === 0 && (
            <Card className="p-10 text-center col-span-full">
              <FileText className="mx-auto text-slate-400" />
              <div className="mt-3 text-sm font-medium text-slate-800 dark:text-slate-100">No notes found</div>
              <div className="text-xs text-slate-500">Try changing filters or upload the first note.</div>
            </Card>
          )}

          {filtered.map((n) => (
            <Card key={n.id} className="overflow-hidden group hover:shadow-xl transition">
              <div className={classNames("h-1.5 w-full bg-gradient-to-r", gradientFor(parseInt(n.semester) || 1))} />
              <div className="p-5">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="text-md text-slate-500">{n.branch} • Sem {n.semester} • {n.subject}</div>
                    <h3 className="mt-1 text-md font-semibold text-slate-900 dark:text-white line-clamp-2">{n.title}</h3>
                    <div className="mt-1 flex items-center gap-2 text-md text-slate-500">
                      <CalendarDays size={14} />
                      <span>{new Date(n.uploadedAt).toLocaleDateString()}</span>
                      <span>•</span>
                      <span className="inline-flex items-center gap-1">
                        <FileIcon size={14} />
                        {n.fileType.toUpperCase()} • {n.sizeKB} KB
                      </span>
                    </div>
                  </div>
                  <span className="inline-flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-xl bg-slate-900 text-white dark:bg-white dark:text-slate-900">
                    {n.uploaderName.slice(0, 1).toUpperCase()}
                  </span>
                </div>

                <div className="mt-4 flex items-center gap-2">
                  <a
                    href={n.fileUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-2 rounded-xl border border-slate-200 dark:border-slate-800 px-3 py-2 text-md font-medium text-slate-800 dark:text-slate-100 hover:bg-slate-50 dark:hover:bg-slate-800"
                  >
                    <Eye size={16} />
                    View
                  </a>
                  <button
                    onClick={() => download(n)}
                    className="inline-flex items-center gap-2 rounded-xl bg-slate-900 px-3 py-2 text-md font-medium text-white dark:bg-white dark:text-slate-900"
                  >
                    <Download size={16} />
                    Download
                  </button>
                  <div className="ml-auto text-xs text-slate-500">{n.downloads} downloads</div>
                </div>

                <div className="mt-4 text-md text-slate-500">
                  Uploaded by <span className="font-medium text-slate-700 dark:text-slate-200">{n.uploaderName}</span>
                  {currentUser?.id === n.uploaderId && <span className="ml-2 rounded-lg bg-emerald-50 px-2 py-0.5 text-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-200">You</span>}
                </div>
              </div>
            </Card>
          ))}
        </div>
      </div>
    </section>
  );
}

/**
 * Dashboard (user notes)
 */
function UserDashboard({ user, notes, onDownload }: { user: User | null; notes: Note[]; onDownload?: (id: string) => void }) {
  if (!user) return null;
  const mine = notes.filter((n) => n.uploaderId === user.id);
  return (
    <section className="py-8">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <Card className="p-6">
          <div className="flex items-start justify-between gap-4 sm:flex-row flex-col">
            <div className="flex items-center gap-3">
              <span
                className="inline-flex h-11 w-11 items-center justify-center rounded-xl text-white text-lg font-semibold"
                style={{ background: user.avatarColor || "#6366F1" }}
              >
                {user.name.slice(0, 1).toUpperCase()}
              </span>
              <div>
                <div className="text-2xl font-semibold text-slate-900 dark:text-white">{user.name}</div>
                <div className="text-xl text-slate-400 ">{user.email}</div>
              </div>
            </div>
            <div className="text-right flex flex-row sm:flex-col max-sm:gap-1">
              <div className="text-xl font-semibold text-slate-900 dark:text-white">Your uploads :</div>
              <div className="text-xl font-semibold sm:pt-2">{mine.length}</div>
            </div>
          </div>

          {mine.length > 0 && (
            <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {mine.slice(0, 6).map((n) => (
                <div key={n.id} className="rounded-xl border border-slate-200  dark:border-slate-800 p-4">
                  <div className="text-md text-slate-500">{n.branch} • Sem {n.semester} • {n.subject}</div>
                  <div className="mt-1 text-lg font-medium text-slate-900 dark:text-white line-clamp-2">{n.title}</div>
                  <div className="mt-2 flex items-center gap-2 text-md text-slate-500">
                    <FileIcon size={14} />
                    {n.fileType.toUpperCase()} • {n.sizeKB} KB • {n.downloads} downloads
                  </div>
                  <div className="mt-3 flex gap-2">
                    <a
                      href={n.fileUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-800 px-2.5 py-1.5 text-xs"
                    >
                      <Eye size={14} /> View
                    </a>
                    <button
                      onClick={() => {
                        if (onDownload) onDownload(n.id);
                        const a = document.createElement("a");
                        a.href = n.fileUrl;
                        a.download = n.fileName || `note-${n.id}`;
                        document.body.appendChild(a);
                        a.click();
                        a.remove();
                      }}
                      className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-white dark:bg-white dark:text-slate-900"
                    >
                      <Download size={14} /> Download
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>
    </section>
  );
}

/**
 * Footer (using provided content with social icons)
 */
function Footer() {
  return (
    <footer className="mt-12">
      <div className="bg-[#0b1220] text-gray-300 px-6 sm:px-10 py-14">
        <div className="mx-auto max-w-7xl grid md:grid-cols-2 lg:grid-cols-4 gap-10">
          <div>
            <div className="mb-3 flex items-center gap-2">
              <span className="inline-flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-600 to-violet-600 text-white">
                <img src="LOGO.jpg" alt="logo" />
              </span>
              <span className="font-semibold text-xl text-white">GNIEM Study-Hub</span>

            </div>
            <div className="w-full h-[2px] bg-[#903] mb-4"></div>

            <p className="text-lg text-white/60">
              A modern, secure platform to upload and access verified notes across branches and semesters.
            </p>
            <p className="text-lg pt-2">
              <a
                href="tel:+918725002704"
                className="text-white/60 hover:text-white transition duration-300"
              >
                📞 +91-8725002704
              </a>
            </p>

            <p className="text-lg pt-2">
              <a
                href="mailto:gniem2009@gmail.com"
                className="text-white/60 hover:text-white transition duration-300"
              >
                ✉️ gniem2009@gmail.com
              </a>
            </p>
            <div className="mt-4 flex items-center gap-3">
              <a
                href="https://twitter.com"
                target="_blank"
                rel="noreferrer"
                className="inline-flex h-9 w-9 items-center justify-center rounded-xl bg-white/10 ring-1 ring-white/10 hover:bg-white/15"
                aria-label="Twitter"
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M22.46 6c-.77.35-1.6.58-2.46.69a4.3 4.3 0 0 0 1.88-2.37 8.59 8.59 0 0 1-2.72 1.04 4.28 4.28 0 0 0-7.29 3.9A12.14 12.14 0 0 1 3.16 4.6a4.28 4.28 0 0 0 1.32 5.71 4.27 4.27 0 0 1-1.94-.54v.05a4.29 4.29 0 0 0 3.44 4.2 4.3 4.3 0 0 1-1.93.07 4.29 4.29 0 0 0 4 2.98A8.6 8.6 0 0 1 2 19.54a12.1 12.1 0 0 0 6.56 1.92c7.88 0 12.2-6.53 12.2-12.2 0-.19 0-.37-.01-.56A8.68 8.68 0 0 0 24 4.56a8.48 8.48 0 0 1-2.54.7z" /></svg>
              </a>
              <a
                href="https://facebook.com"
                target="_blank"
                rel="noreferrer"
                className="inline-flex h-9 w-9 items-center justify-center rounded-xl bg-white/10 ring-1 ring-white/10 hover:bg-white/15"
                aria-label="Facebook"
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M22 12.07C22 6.48 17.52 2 11.93 2S2 6.48 2 12.07c0 5.01 3.66 9.16 8.44 9.93v-7.03H7.9v-2.9h2.54V9.84c0-2.5 1.49-3.88 3.77-3.88 1.09 0 2.23.2 2.23.2v2.45h-1.26c-1.24 0-1.63.77-1.63 1.56v1.87h2.78l-.44 2.9h-2.34V22c4.78-.77 8.44-4.92 8.44-9.93z" /></svg>
              </a>
              <a
                href="https://instagram.com"
                target="_blank"
                rel="noreferrer"
                className="inline-flex h-9 w-9 items-center justify-center rounded-xl bg-white/10 ring-1 ring-white/10 hover:bg-white/15"
                aria-label="Instagram"
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M7 2C4.24 2 2 4.24 2 7v10c0 2.76 2.24 5 5 5h10c2.76 0 5-2.24 5-5V7c0-2.76-2.24-5-5-5H7zm10 2c1.65 0 3 1.35 3 3v10c0 1.65-1.35 3-3 3H7c-1.65 0-3-1.35-3-3V7c0-1.65 1.35-3 3-3h10zm-5 3a5 5 0 1 0 0 10 5 5 0 0 0 0-10zm0 2a3 3 0 1 1 0 6 3 3 0 0 1 0-6zm4.5-.75a1.25 1.25 0 1 0 0 2.5 1.25 1.25 0 0 0 0-2.5z" /></svg>
              </a>
              <a
                href="https://linkedin.com"
                target="_blank"
                rel="noreferrer"
                className="inline-flex h-9 w-9 items-center justify-center rounded-xl bg-white/10 ring-1 ring-white/10 hover:bg-white/15"
                aria-label="LinkedIn"
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M4.98 3.5a2.5 2.5 0 1 1 0 5.001 2.5 2.5 0 0 1 0-5zM3 9h4v12H3zM9 9h3.8v1.64h.05c.53-1 1.82-2.05 3.75-2.05 4.01 0 4.75 2.64 4.75 6.07V21H17v-5.2c0-1.24-.02-2.84-1.73-2.84-1.73 0-1.99 1.35-1.99 2.75V21H9z" /></svg>
              </a>
            </div>
          </div>

          <div>
            <h2 className="text-white font-semibold text-xl mb-3">Quick Links</h2>
            <div className="w-full h-[2px] bg-[#903] mb-4"></div>
            <ul className="space-y-2 text-lg">
              {[
                ["About Us", "https://gniem.ac.in/about-us.php"],
                ["Rules & Regulations", "https://gniem.ac.in/rules-regulations.php"],
                ["Online Registration", "https://gniem.ac.in/online-registration.php"],
                ["Job Application", "https://gniem.ac.in/job-application.php"],
                ["Activities", "https://gniem.ac.in/activities.php"],
                ["Contact Us", "https://gniem.ac.in/contact-us.php"],
              ].map(([label, href]) => (
                <li key={label}>
                  <a href={href} target="_blank" rel="noreferrer" className="text-white/60 hover:text-white transition">
                    {label}
                  </a>
                </li>
              ))}
            </ul>
          </div>

          <div>
            <h2 className="text-white font-semibold text-xl mb-3">Departments</h2>
            <div className="w-full h-[2px] bg-[#903] mb-4"></div>
            <ul className="space-y-2 text-lg">
              {[
                ["Civil Engineering", "https://gniem.ac.in/civil-engg.php"],
                ["Computer Science Engineering", "https://gniem.ac.in/computer-science-engg.php"],
                ["Electrical Engineering", "https://gniem.ac.in/electrical.php"],
                ["Mechanical Engineering", "https://gniem.ac.in/mechanical.php"],
                ["Bachelor of Computer Applications", "https://gniem.ac.in/bca.php"],
                ["Hotel Management(BHMCT & B.Voc)", "https://gniem.ac.in/hm.php"],
                ["Fashion Design(B.Sc)", "https://gniem.ac.in/fashion-design.php"],
                ["Post Graduate Diploma (PGDCA)", "https://gniem.ac.in/bca-diploma.php"],
              ].map(([label, href]) => (
                <li key={label}>
                  <a href={href} target="_blank" rel="noreferrer" className="text-white/60 hover:text-white transition">
                    {label}
                  </a>
                </li>
              ))}
            </ul>
          </div>

          <div>
            <h2 className="text-white font-semibold text-xl mb-3">Student Corner</h2>
            <div className="w-full h-[2px] bg-[#903] mb-4"></div>
            <ul className="space-y-2 text-lg">
              {[
                ["Academic Calendar", "https://gniem.ac.in/academic-calendar.php"],
                ["List of Holidays", "https://gniem.ac.in/holidays.php"],
                ["Syllabus", "https://gniem.ac.in/syllabus.php"],
                ["Brochure", "https://gniem.ac.in/brochure.php"],
                ["Anti-Ragging Affidavit", "https://gniem.ac.in/anti-ragging-affidavit.php"],
                ["Student Grievance Form", "https://gniem.ac.in/student-grievance-form.php"],
              ].map(([label, href]) => (
                <li key={label}>
                  <a href={href} target="_blank" rel="noreferrer" className="text-white/60 hover:text-white transition">
                    {label}
                  </a>
                </li>
              ))}
            </ul>
          </div>
        </div>
        {/* 
        <div className="mx-auto max-w-7xl mt-10 pt-6 border-t border-white/10 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-white/50">
          <div>© {new Date().getFullYear()} CollegeNotes. All rights reserved.</div>
          <div className="flex items-center gap-4">
            <a href="#" className="hover:text-white">Privacy</a>
            <a href="#" className="hover:text-white">Terms</a>
            <a href="#" className="hover:text-white">Support</a>
          </div>
        </div> */}
      </div>
    </footer>
  );
}

/**
 * Main App
 */
export default function App() {
  const [dark] = useState(false);
  const [current, setCurrent] = useState("home");
  const [authOpen, setAuthOpen] = useState(false);
  const [authMode, setAuthMode] = useState<"login" | "signup">("login");
  const [user, setUser] = useState<User | null>(null);
  const [notes, setNotes] = useState<Note[]>([]);
  const { toasts, push, remove } = useToasts();

  // load persisted
  useEffect(() => {
    const u = readLS<User | null>(LS_AUTH, null);
    if (u) setUser(u);
    const n = readLS<Note[]>(LS_NOTES, []);
    if (n.length === 0) {
      const seed: Note[] = [
        {
          id: uid(),
          title: "DBMS Unit 1 — ER Model & Relational Algebra",
          branch: "CSE",
          semester: "5",
          subject: "DBMS",
          uploaderId: "seed1",
          uploaderName: "Aarav Sharma",
          fileName: "dbms-unit1.pdf",
          fileType: "pdf",
          fileUrl: "data:application/pdf;base64,JVBERi0xLjQK",
          sizeKB: 820,
          uploadedAt: Date.now() - 1000 * 60 * 60 * 24 * 5,
          downloads: 132,
        },
        {
          id: uid(),
          title: "Operating Systems — Scheduling Algorithms (Notes)",
          branch: "IT",
          semester: "4",
          subject: "Operating Systems",
          uploaderId: "seed2",
          uploaderName: "Ishita Verma",
          fileName: "os-scheduling.pdf",
          fileType: "pdf",
          fileUrl: "data:application/pdf;base64,JVBERi0xLjQK",
          sizeKB: 640,
          uploadedAt: Date.now() - 1000 * 60 * 60 * 24 * 8,
          downloads: 201,
        },
        {
          id: uid(),
          title: "Digital Electronics — K-Map Examples",
          branch: "ECE",
          semester: "3",
          subject: "Digital Electronics",
          uploaderId: "seed3",
          uploaderName: "Rahul Mehta",
          fileName: "kmap-examples.pdf",
          fileType: "pdf",
          fileUrl: "data:application/pdf;base64,JVBERi0xLjQK",
          sizeKB: 540,
          uploadedAt: Date.now() - 1000 * 60 * 60 * 24 * 12,
          downloads: 89,
        },
      ];
      setNotes(seed);
      writeLS(LS_NOTES, seed);
    } else {
      setNotes(n);
    }
  }, []);

  // dark mode class on html
  useEffect(() => {
    const root = document.documentElement;
    if (dark) root.classList.add("dark");
    else root.classList.remove("dark");
  }, [dark]);

  const sectionRefs = {
    home: useRef<HTMLElement | null>(null),
    upload: useRef<HTMLElement | null>(null),
    browse: useRef<HTMLElement | null>(null),
    events: useRef<HTMLElement | null>(null),
  };

  const handleNavigate = (id: string) => {
    setCurrent(id);
    const el = document.getElementById(id);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const handleAuth = (u: User) => {
    setUser(u);
    writeLS(LS_AUTH, u);
  };

  const handleLogout = () => {
    setUser(null);
    writeLS(LS_AUTH, null);
    push({ type: "info", title: "Logged out" });
  };

  const openLogin = () => {
    setAuthMode("login");
    setAuthOpen(true);
  };

  const onUploaded = (note: Note) => {
    setNotes((prev) => {
      const updated = [note, ...prev];
      writeLS(LS_NOTES, updated);
      return updated;
    });
    handleNavigate("browse");
  };

  const incrementDownload = (id: string) => {
    setNotes((prev) => {
      const updated = prev.map((n) => (n.id === id ? { ...n, downloads: n.downloads + 1 } : n));
      writeLS(LS_NOTES, updated);
      return updated;
    });
  };

  return (
    <div className="min-h-screen bg-[#1f3558] text-slate-900 dark:text-slate-100 antialiased">
      <Navbar
        onNavigate={handleNavigate}
        current={current}
        user={user}
        onLogin={openLogin}
        onLogout={handleLogout}
      // dark={dark}
      // toggleDark={() => setDark((d) => !d)}
      />

      <main>
        <section ref={sectionRefs.home as any}><Hero onCTA={handleNavigate} /></section>

        <UserDashboard user={user} notes={notes} onDownload={incrementDownload} />

        <section ref={sectionRefs.upload as any}>
          <UploadNotes user={user} onLogin={openLogin} pushToast={push} onUploaded={onUploaded} />
        </section>
        <section ref={sectionRefs.events as any}>
          <Courses />
        </section>

        <section ref={sectionRefs.browse as any}>
          <BrowseNotes notes={notes} currentUser={user} onDownload={incrementDownload} />
        </section>

        {/* <section ref={sectionRefs.events as any}>
          <Events />
        </section> */}
      </main>

      <Footer />

      <AuthModal open={authOpen} onClose={() => setAuthOpen(false)} onAuth={handleAuth} mode={authMode} setMode={setAuthMode} pushToast={push} />

      <Toasts toasts={toasts} remove={remove} />
    </div>
  );
}
