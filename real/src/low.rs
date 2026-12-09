use std::io::{Read, Write};
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use rppal::uart::{Parity, Queue, Uart};

const BROADCAST_ID: u8 = 0xFE;
const WRITE: u8 = 0x03;
const TORQUE_ENABLE_REGISTER: u8 = 40;
const REG_GOAL_POSITION: u8 = 42;
const BAUD_RATE: u32 = 1_000_000;

pub struct ServoBus {
    uart: Uart,
}

impl ServoBus {
    pub fn new() -> Result<Self> {
        let mut uart = Uart::new(BAUD_RATE, Parity::None, 8, 1)?;
        uart.set_write_mode(true)?;
        uart.set_read_mode(0, Duration::from_millis(100))?;
        uart.flush(Queue::Input)?;

        Ok(Self { uart })
    }

    /// Set a servo's target position, and speed. Time is always set to zero
    pub fn set_position(&mut self, id: u8, position: u16, speed: u16) -> Result<()> {
        // Matches the default SCSCL byte order (End = 1).
        let mut data = [0u8; 6];
        data[0..2].copy_from_slice(&position.to_be_bytes());
        data[2..4].copy_from_slice(&0u16.to_be_bytes());
        data[4..6].copy_from_slice(&speed.to_be_bytes());

        self.write_register(id, REG_GOAL_POSITION, &data)
    }

    pub fn read_register(&mut self, id: u8, address: u8, count: u8) -> Result<Vec<u8>> {
        if count == 0 {
            bail!("read length must be at least one byte");
        }

        // READ packet parameters are the starting address and byte count.
        let mut packet = vec![0xFF, 0xFF, id, 4, 0x02, address, count];
        let sum = packet[2..]
            .iter()
            .fold(0u8, |sum, &byte| sum.wrapping_add(byte));
        packet.push(!sum);

        let mut sent = 0;
        while sent < packet.len() {
            let n = self.uart.write(&packet[sent..])?;
            if n == 0 {
                bail!("UART write returned zero bytes");
            }
            sent += n;
        }
        self.uart.drain()?;

        // Find the FF FF response header, allowing for stray bytes before it.
        let mut previous_was_ff = false;
        let mut found_header = false;
        for _ in 0..32 {
            let mut byte = [0u8; 1];
            if self.uart.read(&mut byte)? == 0 {
                bail!("timed out waiting for servo response");
            }

            if previous_was_ff && byte[0] == 0xFF {
                found_header = true;
                break;
            }
            previous_was_ff = byte[0] == 0xFF;
        }
        if !found_header {
            bail!("servo response header not found");
        }

        // Response fields after the header: ID, length, status, data, checksum.
        let mut response_header = [0u8; 3];
        self.read_uart_exact(&mut response_header)?;

        let [response_id, response_len, status] = response_header;
        if response_id != id {
            bail!("response ID mismatch: expected {id}, got {response_id}");
        }
        if response_len != count + 2 {
            bail!("unexpected response length: {response_len}");
        }

        let mut data = vec![0u8; count as usize];
        self.read_uart_exact(&mut data)?;

        let mut checksum = [0u8; 1];
        self.read_uart_exact(&mut checksum)?;

        let sum = data.iter().fold(
            response_id.wrapping_add(response_len).wrapping_add(status),
            |sum, &byte| sum.wrapping_add(byte),
        );
        if checksum[0] != !sum {
            bail!("invalid checksum in servo response");
        }
        if status != 0 {
            return Err(anyhow!("servo {id} reported status 0x{status:02X}"));
        }

        Ok(data)
    }

    fn read_uart_exact(&mut self, mut buffer: &mut [u8]) -> Result<()> {
        while !buffer.is_empty() {
            let n = self.uart.read(buffer)?;
            if n == 0 {
                bail!("timed out reading servo response");
            }
            buffer = &mut buffer[n..];
        }
        Ok(())
    }

    pub fn read_all(&mut self, id: u8) -> Result<(u16, u16, f32, f32, u8, i32)> {
        let bytes = self.read_register(id, 56, 15)?;
        let pos = u16::from_be_bytes([bytes[0], bytes[1]]);
        let speed = u16::from_be_bytes([bytes[2], bytes[3]]);
        let load = {
            let raw = u16::from_be_bytes([bytes[4], bytes[5]]);
            let magnitude = (raw & !(1 << 10)) as f32;
            let signed = if raw & (1 << 10) != 0 {
                -magnitude
            } else {
                magnitude
            };
            signed / 1000.0
        };
        let voltage = bytes[6] as f32 * 10.0;
        let temp = bytes[7];
        let current = {
            let raw = u16::from_be_bytes([bytes[13], bytes[14]]);
            let magnitude = i32::from(raw & 0x7FFF);
            if raw & 0x8000 != 0 {
                -magnitude
            } else {
                magnitude
            }
        };
        Ok((pos, speed, load, voltage, temp, current))
    }

    /// units in steps: 0-1023
    pub fn get_position(&mut self, id: u8) -> Result<u16> {
        let bytes = self.read_register(id, 56, 2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    /// in steps per second
    pub fn get_speed(&mut self, id: u8) -> Result<u16> {
        let bytes = self.read_register(id, 58, 2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    /// percent, ranges from 0-1
    pub fn get_load(&mut self, id: u8) -> Result<f32> {
        let bytes = self.read_register(id, 60, 2)?;
        let raw = u16::from_be_bytes([bytes[0], bytes[1]]);

        let magnitude = (raw & !(1 << 10)) as f32;
        let signed = if raw & (1 << 10) != 0 {
            -magnitude
        } else {
            magnitude
        };

        Ok(signed / 1000.0)
    }

    /// in volts
    pub fn get_voltage(&mut self, id: u8) -> Result<f32> {
        let bytes = self.read_register(id, 62, 1)?;
        Ok(bytes[0] as f32 * 10.0)
    }

    /// in degrees celsius
    pub fn get_temp(&mut self, id: u8) -> Result<u8> {
        let bytes = self.read_register(id, 63, 2)?;
        Ok(bytes[0])
    }

    pub fn get_current(&mut self, id: u8) -> Result<i32> {
        let bytes = self.read_register(id, 69, 2)?;
        let raw = u16::from_be_bytes([bytes[0], bytes[1]]);

        let magnitude = i32::from(raw & 0x7FFF);
        Ok(if raw & 0x8000 != 0 {
            -magnitude
        } else {
            magnitude
        })
    }

    /// Enable or disable a servo's torque.
    pub fn set_torque(&mut self, id: u8, enabled: bool) -> Result<()> {
        self.write_register(id, TORQUE_ENABLE_REGISTER, &[u8::from(enabled)])
    }

    pub fn set_lock(&mut self, id: u8, enabled: bool) -> Result<()> {
        self.write_register(id, 48, &[u8::from(enabled)])
    }

    fn write_register(&mut self, id: u8, address: u8, data: &[u8]) -> Result<()> {
        if data.len() > 252 {
            bail!("write data is too long for the servo packet");
        }

        let len = (data.len() + 3) as u8;
        let mut packet = vec![0xFF, 0xFF, id, len, WRITE, address];
        packet.extend_from_slice(data);

        let sum = packet[2..]
            .iter()
            .fold(0u8, |sum, &byte| sum.wrapping_add(byte));
        packet.push(!sum);

        let mut sent = 0;
        while sent < packet.len() {
            let n = self.uart.write(&packet[sent..])?;
            if n == 0 {
                bail!("UART write returned zero bytes");
            }
            sent += n;
        }
        self.uart.drain()?;

        // Broadcast commands have no acknowledgement.
        if id == BROADCAST_ID {
            return Ok(());
        }

        let mut ack = [0u8; 6];
        let mut received = 0;
        while received < ack.len() {
            let n = self.uart.read(&mut ack[received..])?;
            if n == 0 {
                break;
            }
            received += n;
        }

        let valid = received == 6
            && ack[0..2] == [0xFF, 0xFF]
            && ack[2] == id
            && ack[3] == 2
            && ack[5] == !(ack[2].wrapping_add(ack[3]).wrapping_add(ack[4]));

        if !valid {
            bail!("no valid acknowledgement from servo {id}: {ack:02X?}");
        }
        if ack[4] != 0 {
            bail!("servo {id} reported error 0x{:02X}", ack[4]);
        }

        Ok(())
    }
}
