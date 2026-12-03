//! Background multithreaded full-column chunk meshing via `exact_game_render::Jobs`
//! (native worker pool on macOS/iOS/Android/Linux, Web Workers on Web, deterministic inline under agent clock).

use crate::mesher::{build_column_mesh, ColumnMesh};
use exact_game_render::{Cancel, Job, JobError, Jobs, Limits, RemoteJob, WireJob};

pub type ColumnCoord = [i32; 2];

pub const REMOTE: &[RemoteJob] = &[RemoteJob::of::<MeshJob>()];

pub const LIMITS: Limits = Limits {
    queued_bytes: 1024 * 1024,
    running: 8,
    completed_bytes: 128 * 1024 * 1024,
    take_per_frame: 96,
};

pub struct MeshJob {
    pub seed: u64,
    pub coord: ColumnCoord,
    pub lod: u8,
}

pub struct MeshOutput {
    pub coord: ColumnCoord,
    pub lod: u8,
    pub mesh: ColumnMesh,
}

impl Job for MeshJob {
    type Output = MeshOutput;

    fn bytes(&self) -> usize {
        size_of::<Self>()
    }

    fn output_bytes(output: &Self::Output) -> usize {
        size_of::<Self::Output>() + output.mesh.byte_size()
    }

    fn run(self, cancel: &Cancel) -> Result<Self::Output, JobError> {
        if cancel.is_set() {
            return Err(JobError("column mesh cancelled".into()));
        }
        let mesh = build_column_mesh(self.seed, self.coord[0], self.coord[1], self.lod);
        Ok(MeshOutput {
            coord: self.coord,
            lod: self.lod,
            mesh,
        })
    }
}

impl WireJob for MeshJob {
    const NAME: &'static str = "voxel-world.column-mesh";

    fn encode(&self, out: &mut Vec<u8>) {
        out.reserve(17);
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.extend_from_slice(&self.coord[0].to_le_bytes());
        out.extend_from_slice(&self.coord[1].to_le_bytes());
        out.push(self.lod);
    }

    fn decode(bytes: &[u8]) -> Result<Self, JobError> {
        if bytes.len() != 17 {
            return Err(JobError("invalid mesh job input length".into()));
        }
        let seed = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let cx = i32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let cz = i32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let lod = bytes[16];
        Ok(Self {
            seed,
            coord: [cx, cz],
            lod,
        })
    }

    fn encode_output(output: &Self::Output, out: &mut Vec<u8>) {
        let m = &output.mesh;
        let cap = 56
            + m.solid_vertices.len()
            + m.solid_indices.len()
            + m.foliage_vertices.len()
            + m.foliage_indices.len()
            + m.water_vertices.len()
            + m.water_indices.len();
        out.reserve(cap);
        out.extend_from_slice(&output.coord[0].to_le_bytes());
        out.extend_from_slice(&output.coord[1].to_le_bytes());
        out.extend_from_slice(&u32::from(output.lod).to_le_bytes());
        out.extend_from_slice(&m.min_y.to_le_bytes());
        out.extend_from_slice(&m.max_y.to_le_bytes());
        out.extend_from_slice(&m.solid_index_count.to_le_bytes());
        out.extend_from_slice(&(m.solid_vertices.len() as u32).to_le_bytes());
        out.extend_from_slice(&(m.solid_indices.len() as u32).to_le_bytes());
        out.extend_from_slice(&m.foliage_index_count.to_le_bytes());
        out.extend_from_slice(&(m.foliage_vertices.len() as u32).to_le_bytes());
        out.extend_from_slice(&(m.foliage_indices.len() as u32).to_le_bytes());
        out.extend_from_slice(&m.water_index_count.to_le_bytes());
        out.extend_from_slice(&(m.water_vertices.len() as u32).to_le_bytes());
        out.extend_from_slice(&(m.water_indices.len() as u32).to_le_bytes());
        out.extend_from_slice(&m.solid_vertices);
        out.extend_from_slice(&m.solid_indices);
        out.extend_from_slice(&m.foliage_vertices);
        out.extend_from_slice(&m.foliage_indices);
        out.extend_from_slice(&m.water_vertices);
        out.extend_from_slice(&m.water_indices);
    }

    fn decode_output(bytes: &[u8]) -> Result<Self::Output, JobError> {
        if bytes.len() < 56 {
            return Err(JobError("short mesh job output".into()));
        }
        let mut pos = 0usize;
        let mut read_u32 = || -> Result<u32, JobError> {
            let s = bytes
                .get(pos..pos + 4)
                .ok_or_else(|| JobError("truncated mesh header".into()))?;
            pos += 4;
            Ok(u32::from_le_bytes(s.try_into().unwrap()))
        };
        let cx = read_u32()? as i32;
        let cz = read_u32()? as i32;
        let lod = read_u32()? as u8;
        let min_y = read_u32()? as i32;
        let max_y = read_u32()? as i32;
        let solid_index_count = read_u32()?;
        let sv_len = read_u32()? as usize;
        let si_len = read_u32()? as usize;
        let foliage_index_count = read_u32()?;
        let fv_len = read_u32()? as usize;
        let fi_len = read_u32()? as usize;
        let water_index_count = read_u32()?;
        let wv_len = read_u32()? as usize;
        let wi_len = read_u32()? as usize;

        let take = |pos: &mut usize, len: usize| -> Result<Vec<u8>, JobError> {
            let end = pos
                .checked_add(len)
                .ok_or_else(|| JobError("length overflow".into()))?;
            let slice = bytes
                .get(*pos..end)
                .ok_or_else(|| JobError("truncated mesh payload".into()))?;
            *pos = end;
            Ok(slice.to_vec())
        };

        let solid_vertices = take(&mut pos, sv_len)?;
        let solid_indices = take(&mut pos, si_len)?;
        let foliage_vertices = take(&mut pos, fv_len)?;
        let foliage_indices = take(&mut pos, fi_len)?;
        let water_vertices = take(&mut pos, wv_len)?;
        let water_indices = take(&mut pos, wi_len)?;

        Ok(MeshOutput {
            coord: [cx, cz],
            lod,
            mesh: ColumnMesh {
                min_y,
                max_y,
                solid_vertices,
                solid_indices,
                solid_index_count,
                foliage_vertices,
                foliage_indices,
                foliage_index_count,
                water_vertices,
                water_indices,
                water_index_count,
            },
        })
    }
}

pub fn new_queue() -> Jobs<MeshJob> {
    Jobs::remote(LIMITS)
}

#[inline]
pub fn column_key([cx, cz]: ColumnCoord, lod: u8) -> u64 {
    let x = (cx as i64 & 0x00ff_ffff) as u64;
    let z = (cz as i64 & 0x00ff_ffff) as u64;
    (x << 32) | (z << 8) | u64::from(lod)
}
