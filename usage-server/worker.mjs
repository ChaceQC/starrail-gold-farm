export default {
  async fetch(request, env) {
    if (new URL(request.url).pathname !== "/usage") {
      return new Response(null, { status: 404 });
    }
    if (request.method !== "POST") {
      return new Response(null, { status: 405, headers: { Allow: "POST" } });
    }

    const body = await request.json().catch(() => null);
    if (body === null || typeof body !== "object" || Object.keys(body).length !== 3) {
      return new Response(null, { status: 400 });
    }
    const { device_id, session_id, duration_seconds } = body;
    if (
      typeof device_id !== "string" || !/^[0-9a-f]{64}$/.test(device_id) ||
      typeof session_id !== "string" || !/^[0-9a-f]{32}$/.test(session_id) ||
      (duration_seconds !== null &&
        (!Number.isSafeInteger(duration_seconds) || duration_seconds < 0))
    ) {
      return new Response(null, { status: 400 });
    }

    await env.USAGE_DB.prepare(`
      INSERT INTO usage_sessions (device_id, session_id, duration_seconds)
      VALUES (?, ?, ?)
      ON CONFLICT (device_id, session_id) DO UPDATE
        SET duration_seconds = excluded.duration_seconds
        WHERE usage_sessions.duration_seconds IS NULL
          AND excluded.duration_seconds IS NOT NULL
    `).bind(device_id, session_id, duration_seconds).run();

    return new Response(null, { status: 204 });
  },
};
